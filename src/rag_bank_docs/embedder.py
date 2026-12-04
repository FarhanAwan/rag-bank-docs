"""Turn text into vectors. Two embedders with one interface: embed(list[str]) -> unit vectors.

    SentenceTransformerEmbedder  a real embedding model (default all-MiniLM-L6-v2, 384 numbers
                                 per text), runs on CPU, loaded ONLY from the local cache: this
                                 code never downloads anything by itself.
    HashingEmbedder              offline fallback, numpy only: words and word pairs are hashed
                                 into 512 buckets. It matches words, not meaning (like the keyword
                                 baseline, but with weights), so "charged twice" will still not
                                 find "duplicate charge". Good for tests and for a laptop with no model.

One-time model download (needs internet, ~90 MB), then everything runs offline:
    python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

Day 14 (deploy): a cloud host starts with an empty cache. Set RAG_ALLOW_DOWNLOAD=1 there (and
only there) to let the model download once on the first start; RAG_EMBEDDER=st|hash|auto still
picks the embedder. The Hugging Face Docker image downloads it at build time instead.

Every vector is normalised to length 1, so cosine similarity is just the dot product
(book p. 206: cosine = dot product divided by the product of the lengths).
"""
import math
import os
import re
import zlib

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
STOPWORDS = set("""a an the is are was were be been to of in on at for and or if my me i you your
do does did how what which when who can will with by from it this that there as not no much
many long any all its our we they them their than then so get take must""".split())


def normalise(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def cosine(a, b):
    """Book's formula, kept for teaching: dot / (|a| * |b|)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


class HashingEmbedder:
    """Bag of words + word pairs, hashed into `dim` buckets, log-scaled counts."""

    kind = "hash"
    default_min_score = 0.15            # scores are lower than a real model's; tuned on Day 13

    def __init__(self, dim=512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    @staticmethod
    def _features(text):
        words = [w.rstrip("s") if len(w) > 3 else w            # tiny stemmer: "charges" -> "charge"
                 for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts = {}
            for feat in self._features(text):
                idx = zlib.crc32(feat.encode()) % self.dim     # same word -> same bucket, always
                counts[idx] = counts.get(idx, 0) + 1
            for idx, n in counts.items():
                out[row, idx] = 1 + math.log(n)
        return normalise(out)


class SentenceTransformerEmbedder:
    """A real embedding model from the local Hugging Face cache (no download)."""

    kind = "st"
    default_min_score = 0.30            # below this the best chunk is usually off-topic (Day 13)

    def __init__(self, model_name=DEFAULT_MODEL, local_only=True):
        if local_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")        # do not even try the network
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device="cpu", local_files_only=local_only)
        self.name = model_name.split("/")[-1]
        get_dim = (getattr(self.model, "get_embedding_dimension", None)          # newer versions
                   or self.model.get_sentence_embedding_dimension)
        self.dim = get_dim()

    def embed(self, texts):
        vectors = self.model.encode(list(texts), batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=False)
        return normalise(vectors)


def allow_download():
    """True only when RAG_ALLOW_DOWNLOAD is 1/true/yes (a deployed demo with an empty cache)."""
    return os.environ.get("RAG_ALLOW_DOWNLOAD", "").strip().lower() in ("1", "true", "yes")


def make_embedder(kind="auto", model_name=DEFAULT_MODEL, verbose=True):
    """kind: "st" (real model, must be cached), "hash" (offline), "auto" (st if cached, else hash)."""
    kind = os.environ.get("RAG_EMBEDDER", kind)
    if kind == "hash":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(model_name, local_only=not allow_download())
    except Exception as err:                      # not installed, or model not in the cache
        if kind == "st":
            raise RuntimeError(
                f"Embedding model {model_name!r} is not available offline ({err.__class__.__name__}). "
                "Download it once with:\n  python -c \"from sentence_transformers import "
                f"SentenceTransformer as S; S('{model_name}')\"") from err
        if verbose:
            print(f"[embedder] {model_name} not available offline ({err.__class__.__name__}); "
                  "using the hashing embedder (matches words, not meaning).")
        return HashingEmbedder()
