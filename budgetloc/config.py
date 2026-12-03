from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPOS = DATA / "repos"
CACHE = DATA / "cache"
RESULTS = ROOT / "results"
for _d in (DATA, REPOS, CACHE, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

EMBED_MODEL = "Alibaba-NLP/gte-modernbert-base"
EMBED_MAX_TOKENS = 512
LLM_MODEL = "qwen2.5-coder:7b"
OLLAMA_URL = "http://localhost:11434"
