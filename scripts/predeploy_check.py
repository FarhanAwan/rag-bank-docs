"""Day 14: checks to run BEFORE pushing the demo to a public host. Exit code 1 if any fails.

    python scripts/predeploy_check.py

A public demo of a bank project must never carry real data or a secret. This script checks:
  1. data/ holds only the fictional sample policies (data/policies/*.md), each marked fictional
  2. no long card-like numbers in those documents
  3. no secret files (.env, secrets.toml, keys) and no key-like strings in code or docs
  4. requirements.txt is the slim app list (no chromadb / faiss in the deployed image)
  5. the deploy files exist (Dockerfile, Space card with sdk: docker and app_port: 8501)
It is a seat belt, not a security review: read the diff before every push as well.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "venv", "index", "__pycache__", "chroma", "node_modules"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".toml", ".json", ".jsonl", ".yml", ".yaml", ".cfg", ".example", ""}
SECRET_FILES = re.compile(r"^(\.env(\..*)?|secrets\.toml|.*\.pem|.*\.key|id_rsa.*)$")
KEY_PATTERNS = re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}|sk-[A-Za-z0-9]{32,}|hf_[A-Za-z0-9]{30,}"
                          r"|(?:API_KEY|TOKEN|PASSWORD)\s*=\s*['\"][^'\"\s]{8,}['\"]")
CARD_LIKE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def files(root):
    for p in root.rglob("*"):
        if p.is_file() and not (set(p.relative_to(root).parts[:-1]) & SKIP_DIRS):
            yield p


def check_repo(root=ROOT):
    """Return a list of (name, ok, detail)."""
    root = Path(root)
    out = []
    data = [p for p in files(root / "data")] if (root / "data").exists() else []
    stray = [str(p.relative_to(root)) for p in data
             if p.parent != root / "data" / "policies" and "private" not in p.relative_to(root).parts]
    out.append(("only sample policies under data/", not stray, ", ".join(stray) or "data/policies only"))
    policies = sorted((root / "data" / "policies").glob("*.md"))
    unmarked = [p.name for p in policies if "Fictional document" not in p.read_text(encoding="utf-8")]
    out.append(("every policy is marked fictional", bool(policies) and not unmarked,
                ", ".join(unmarked) or f"{len(policies)} documents"))
    cards = [p.name for p in policies if CARD_LIKE.search(p.read_text(encoding="utf-8"))]
    out.append(("no card-like numbers in the policies", not cards, ", ".join(cards) or "none"))
    secret_files = [str(p.relative_to(root)) for p in files(root)
                    if SECRET_FILES.match(p.name) and not p.name.endswith(".example")]
    out.append(("no secret files", not secret_files, ", ".join(secret_files) or "none"))
    leaks = []
    for p in files(root):
        if p.suffix in TEXT_SUFFIXES and p.stat().st_size < 2_000_000 and p.name != Path(__file__).name:
            if KEY_PATTERNS.search(p.read_text(encoding="utf-8", errors="ignore")):
                leaks.append(str(p.relative_to(root)))
    out.append(("no key-like strings", not leaks, ", ".join(leaks) or "none"))
    req = (root / "requirements.txt").read_text(encoding="utf-8") if (root / "requirements.txt").exists() else ""
    pkgs = {re.split(r"[<>=\[ #]", line.strip())[0].lower() for line in req.splitlines()
            if line.strip() and not line.strip().startswith(("#", "-"))}
    slim = {"streamlit", "sentence-transformers", "numpy"} <= pkgs and not pkgs & {"chromadb", "faiss-cpu"}
    out.append(("requirements.txt is the slim app list", slim, ", ".join(sorted(pkgs)) or "missing"))
    card = root / "deploy" / "huggingface" / "README.md"
    card_text = card.read_text(encoding="utf-8") if card.exists() else ""
    ok = ((root / "deploy" / "huggingface" / "Dockerfile").exists() and "sdk: docker" in card_text
          and "app_port: 8501" in card_text)
    out.append(("deploy files present", ok, "deploy/huggingface/{Dockerfile,README.md}"))
    return out


def main():
    results = check_repo()
    for name, ok, detail in results:
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
    failed = [r for r in results if not r[1]]
    print("ready to deploy" if not failed else f"{len(failed)} check(s) failed: fix before pushing")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
