# Deploying the demo (Hugging Face Spaces or Streamlit Community Cloud)

This folder has everything needed to put `app.py` online as a **public demo of the fictional
sample documents**. Nothing here has been deployed by the course; the steps are written to be
followed by hand, and each host's own docs win if they disagree.

## The privacy rule (read first)

- **Only `data/policies/` is ever deployed**: the four fictional "Demo Bank" documents written for
  this project. Never a client's document, not even "just for the demo". Real documents belong
  in `data/private/` (git-ignored) and never leave your machine.
- The demo runs with `RAG_DEMO_MODE=1`: no LLM switch, answers are extractive quotes, so there
  is **no API key, no bill and no text sent to a model provider**. A public page with your API
  key behind it is a bill anyone can run up.
- Secrets never go into git: use the host's secrets box. `secrets.toml.example` shows the names.
- Run the seat belt before every push:

```bash
python scripts/predeploy_check.py      # sample data only, marked fictional, no keys, slim requirements
python -m unittest discover -s tests
```

## What the app needs

| Item | Size / cost | Notes |
|---|---|---|
| `app.py`, `src/`, `data/policies/` | < 100 KB | the only files the Docker image copies |
| `requirements.txt` | numpy, sentence-transformers, streamlit | Chroma, FAISS and pypdf are dev-only (`requirements-dev.txt`) |
| torch (pulled in by sentence-transformers) | CPU wheel ~200 MB; the default Linux wheel adds CUDA libraries of several GB | use the **CPU-only** wheel (both recipes below do) |
| all-MiniLM-L6-v2 | ~90 MB on disk (88 MB in my cache) | downloaded once: at build time (Docker) or first start (`RAG_ALLOW_DOWNLOAD=1`) |
| RAM | ~470 MB measured for the MiniLM pipeline on my laptop (Windows, CPU, without Streamlit) | plan for ~0.6-0.7 GB with Streamlit; free tiers are fine. `RAG_EMBEDDER=hash` needs almost nothing but retrieves worse (eval: 5/9 vs 9/9 hit@3) |
| First request | ~10-60 s (model load; my busy laptop: 12-60 s) | `st.cache_resource` keeps the pipeline for later requests |
| multilingual model (optional) | ~460 MB | not worth it yet: 3/10 passed vs 4/10 in the Day 14 eval |

Environment variables the app reads: `RAG_DEMO_MODE` (1 = public demo), `RAG_ALLOW_DOWNLOAD`
(1 = model may download), `RAG_EMBEDDER` (`auto` | `st` | `hash`). No other secret is needed.

## Option A: Hugging Face Spaces (Docker)

Hugging Face retired the built-in Streamlit SDK for new Spaces in 2025; Streamlit apps now run
as a **Docker Space**. The image below installs CPU-only torch and bakes the model into the image,
so the running app never downloads anything.

1. Create (or sign in to) your Hugging Face account. Spaces on the free CPU hardware are enough.
2. **New Space** -> name `demo-bank-policy-assistant` -> SDK **Docker** -> template **Blank**
   -> hardware **CPU basic (free)** -> visibility Public (or Private first, to check it).
3. Clone the Space repository (it is a git repo):
   ```bash
   git clone https://huggingface.co/spaces/YOUR-HF-USERNAME/demo-bank-policy-assistant
   ```
4. Copy exactly these files into it (from this repo root):
   ```
   deploy/huggingface/Dockerfile   ->  Dockerfile
   deploy/huggingface/README.md    ->  README.md      (Space card: sdk: docker, app_port: 8501)
   app.py, requirements.txt        ->  same names
   src/                            ->  src/
   data/policies/                  ->  data/policies/
   ```
   Do **not** copy `index/`, `data/private/`, `.env`, `results/` or `eval/` (not needed to run).
   In the Space card, replace `YOUR-USERNAME` with your GitHub user name.
5. Commit and push:
   ```bash
   cd demo-bank-policy-assistant
   git add .
   git commit -m "Demo Bank policy assistant: RAG demo on fictional documents"
   git push
   ```
6. Open the Space's **Logs** tab: the build installs torch (CPU), the packages and the model, then
   starts Streamlit on port 8501. When it says "Running", open the **App** tab.
7. Check the demo: ask the five sample questions; "What is the capital of France?" must say
   *Not found in the documents*; the banner must say "FICTIONAL". Then copy the Space URL into the
   GitHub README.

No secrets are needed (`RAG_DEMO_MODE=1` is set in the Dockerfile). If you ever add an LLM to a
private Space, put its key under Settings -> Variables and secrets, never in the Dockerfile.

## Option B: Streamlit Community Cloud (from GitHub)

Community Cloud builds straight from a GitHub repository. Use the entrypoint in
`deploy/streamlit-cloud/`: Community Cloud reads the requirements file **next to the
entrypoint** first, and that one installs CPU-only torch.

1. Push this repo to GitHub (public, or private if your plan allows). Confirm `index/`, `.env`,
   `data/private/` and `.streamlit/secrets.toml` are not in it (`.gitignore` covers them).
2. Sign in to Streamlit Community Cloud with GitHub -> **Create app** -> "Deploy a public app from
   GitHub".
3. Repository: `FarhanAwan/rag-bank-docs`, branch `main`, main file path:
   `deploy/streamlit-cloud/streamlit_app.py`. Pick a custom subdomain if you like.
4. **Advanced settings**: Python 3.11, and in **Secrets** paste the lines from
   `deploy/streamlit-cloud/secrets.toml.example` (`RAG_DEMO_MODE`, `RAG_ALLOW_DOWNLOAD`,
   `RAG_EMBEDDER`). Root-level secrets also become environment variables, which is what the
   app reads.
5. **Deploy**. Watch the log: packages install, then on the first question the model downloads
   (~90 MB) and loads.
6. Same checks as Option A step 7. Free apps go to sleep after a period without visitors and
   wake up on the next visit (the first answer is slow again).

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Build downloads `nvidia-*` packages or runs out of disk | the default (CUDA) torch wheel | Docker: keep the CPU `--index-url` line. Community Cloud: use the `deploy/streamlit-cloud/` entrypoint |
| App says "using the hashing embedder" | model not in the cache and downloads not allowed | `RAG_ALLOW_DOWNLOAD=1` (Community Cloud) or rebuild the Docker image |
| "Over its resource limits" / restarts | RAM | `RAG_EMBEDDER=hash` for a tiny demo, or the Docker Space |
| Space stuck on "Starting" | wrong port | the Space card must say `app_port: 8501`, matching the Dockerfile's `--server.port` |
| A different answer than on your laptop | other package versions | pin the versions you tested (`pip freeze`) in `requirements.txt` |

## After it is live

- README: put the demo URL and the GIF at the top (see the main README's "Demo" section).
- LinkedIn: `docs/linkedin-p1-launch.md` is a draft; post it yourself when the demo works.
- Watch the first days: free hosts sleep, and model downloads can fail on a busy day. A demo
  that fails in an interview is worse than a GIF, so keep the GIF in the README either way.
