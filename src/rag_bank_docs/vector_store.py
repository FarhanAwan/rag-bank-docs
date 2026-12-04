"""Where the chunk vectors live: the agent's long-term (semantic) memory (book p. 203).

Three stores, one interface:
    add(ids, vectors, metadatas, texts)
    query(vector, k, where=None) -> [(score, id, metadata, text)], best first, score = cosine
    delete(doc_id)                 remove every chunk of one document (re-indexing)
    doc_hashes()                   {doc_id: hash} of what is indexed (freshness check)
    count()

    MemoryStore   numpy matrix in RAM. Exact search (compare with every vector), fine up to
                  ~100k chunks. No install, nothing on disk: tests and demos.
    ChromaStore   Chroma: local vector database with metadata filters, persisted to a folder
                  (or in memory). HNSW index = approximate nearest neighbours.
    FaissStore    FAISS exact inner-product index (`pip install faiss-cpu`). Only the vectors
                  live in FAISS; metadata stays in a Python list, filters run after the search.

`where` is a simple dict: {"classification": ["Public", "Internal"], "doc_id": "POL-CX-002"}.
A list means "any of these". Filters are how access control reaches the index: a customer bot
queries with {"classification": ["Public"]} and can never get an Internal chunk back.
"""
import numpy as np


def _matches(meta, where):
    for key, want in (where or {}).items():
        allowed = want if isinstance(want, (list, tuple, set)) else [want]
        if meta.get(key) not in allowed:
            return False
    return True


class MemoryStore:
    name = "memory"

    def __init__(self):
        self.ids, self.metas, self.texts = [], [], []
        self.matrix = None

    def add(self, ids, vectors, metadatas, texts):
        vectors = np.asarray(vectors, dtype=np.float32)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])
        self.ids += list(ids)
        self.metas += list(metadatas)
        self.texts += list(texts)

    def query(self, vector, k=3, where=None):
        if self.matrix is None:
            return []
        scores = self.matrix @ np.asarray(vector, dtype=np.float32)   # all cosines at once
        order = np.argsort(-scores, kind="stable")
        hits = [(float(scores[i]), self.ids[i], self.metas[i], self.texts[i])
                for i in order if _matches(self.metas[i], where)]
        return hits[:k]

    def delete(self, doc_id):
        keep = [i for i, m in enumerate(self.metas) if m.get("doc_id") != doc_id]
        self.ids = [self.ids[i] for i in keep]
        self.metas = [self.metas[i] for i in keep]
        self.texts = [self.texts[i] for i in keep]
        self.matrix = self.matrix[keep] if self.matrix is not None and keep else None

    def doc_hashes(self):
        return {m["doc_id"]: m.get("doc_hash") for m in self.metas}

    def count(self):
        return len(self.ids)


class ChromaStore:
    """Chroma with our own vectors (we never let Chroma embed: it would download a model)."""

    name = "chroma"

    def __init__(self, collection, path=None):
        import chromadb
        from chromadb.config import Settings
        settings = Settings(anonymized_telemetry=False)
        self.client = (chromadb.PersistentClient(path=str(path), settings=settings) if path
                       else chromadb.EphemeralClient(settings=settings))
        self.col = self.client.get_or_create_collection(
            collection, embedding_function=None, metadata={"hnsw:space": "cosine"})

    @staticmethod
    def _where(where):
        if not where:
            return None
        parts = [{k: {"$in": list(v)} if isinstance(v, (list, tuple, set)) else {"$eq": v}}
                 for k, v in where.items()]
        return parts[0] if len(parts) == 1 else {"$and": parts}

    def add(self, ids, vectors, metadatas, texts):
        clean = [{k: v for k, v in m.items() if isinstance(v, (str, int, float, bool))}
                 for m in metadatas]                     # Chroma metadata: scalars only
        self.col.upsert(ids=list(ids), embeddings=np.asarray(vectors).tolist(),
                        metadatas=clean, documents=list(texts))

    def query(self, vector, k=3, where=None):
        n = self.count()
        if not n:
            return []
        res = self.col.query(query_embeddings=[np.asarray(vector).tolist()], n_results=min(k, n),
                             where=self._where(where),
                             include=["metadatas", "documents", "distances"])
        return [(1.0 - d, i, m, t) for d, i, m, t in
                zip(res["distances"][0], res["ids"][0], res["metadatas"][0], res["documents"][0])]

    def delete(self, doc_id):
        self.col.delete(where={"doc_id": {"$eq": doc_id}})

    def doc_hashes(self):
        got = self.col.get(include=["metadatas"])
        return {m["doc_id"]: m.get("doc_hash") for m in got["metadatas"]}

    def count(self):
        return self.col.count()


class FaissStore:
    """FAISS flat index (exact). Not installed on the course machine: compile-checked only."""

    name = "faiss"

    def __init__(self, dim):
        try:
            import faiss
        except ImportError as err:
            raise RuntimeError("FaissStore needs `pip install faiss-cpu`") from err
        self.faiss = faiss
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)            # inner product = cosine for unit vectors
        self.ids, self.metas, self.texts = [], [], []

    def add(self, ids, vectors, metadatas, texts):
        self.index.add(np.asarray(vectors, dtype=np.float32))
        self.ids += list(ids)
        self.metas += list(metadatas)
        self.texts += list(texts)

    def query(self, vector, k=3, where=None):
        if not self.ids:
            return []
        fetch = len(self.ids) if where else min(k, len(self.ids))   # filter after the search
        scores, idx = self.index.search(np.asarray([vector], dtype=np.float32), fetch)
        hits = [(float(s), self.ids[i], self.metas[i], self.texts[i])
                for s, i in zip(scores[0], idx[0]) if i >= 0 and _matches(self.metas[i], where)]
        return hits[:k]

    def delete(self, doc_id):                          # flat index: rebuild without that document
        keep = [i for i, m in enumerate(self.metas) if m.get("doc_id") != doc_id]
        vectors = np.vstack([self.index.reconstruct(i) for i in keep]) if keep else None
        self.index = self.faiss.IndexFlatIP(self.dim)
        ids, metas, texts = self.ids, self.metas, self.texts
        self.ids, self.metas, self.texts = [], [], []
        if vectors is not None:
            self.add([ids[i] for i in keep], vectors, [metas[i] for i in keep], [texts[i] for i in keep])

    def doc_hashes(self):
        return {m["doc_id"]: m.get("doc_hash") for m in self.metas}

    def count(self):
        return len(self.ids)


def make_store(kind, embedder, path=None):
    """kind: memory | chroma | faiss. Chroma gets one collection per embedder (vectors of
    different models have different sizes and meanings, so they must never be mixed)."""
    if kind == "memory":
        return MemoryStore()
    if kind == "chroma":
        return ChromaStore(f"policies__{embedder.name}".replace("/", "_"), path=path)
    if kind == "faiss":
        return FaissStore(embedder.dim)
    raise ValueError(f"unknown store {kind!r}: use memory, chroma or faiss")
