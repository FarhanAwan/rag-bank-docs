# Hugging Face Space (Docker SDK) for rag-bank-docs. Build context = the Space repository root,
# which holds: Dockerfile, README.md (Space card), app.py, requirements.txt, src/, data/policies/.
FROM python:3.11-slim

# Spaces run the container as user 1000; give it a home and a writable model cache.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    RAG_DEMO_MODE=1 \
    RAG_EMBEDDER=auto
WORKDIR /home/user/app

# CPU-only torch first (no CUDA libraries), then the app's packages.
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt

# Download the embedding model at BUILD time, so the running app never needs the network.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

# Copy only what the app needs: an allow-list, not "COPY . ." (no private data, no .env).
COPY --chown=user app.py .
COPY --chown=user src/ src/
COPY --chown=user data/policies/ data/policies/

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
