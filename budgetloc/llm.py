"""LLM selection stage: a local model (served by Ollama) reads the budgeted context pack once and
returns a ranked list of candidate numbers."""
from __future__ import annotations

import json
import time

import requests

from .config import LLM_MODEL, OLLAMA_URL
from .text import truncate_tokens

SYSTEM = "You are an expert software engineer who localizes the code that must change to resolve an issue."
PROMPT = """You are given a GitHub issue and numbered candidate code locations from the repository.
Each candidate is shown as "[number] file_path::qualified_name" followed by either its full source code or only its signature.{hint_note}

### Issue
{issue}

### Candidates
{pack}
### Task
Decide which candidates must be EDITED to resolve the issue. Answer with JSON of the form {{"locations": [numbers]}}, listing up to 10 candidate numbers ordered from most to least likely to need editing."""
SCHEMA = {"type": "object", "required": ["locations"],
          "properties": {"locations": {"type": "array", "items": {"type": "integer"}, "maxItems": 10}}}
ISSUE_CAP = 1200


HINT_NOTE = ' A line starting with "# graph:" lists which other candidates it calls and is called by.'


def build_prompt(issue: str, pack_text: str, hints: bool = False) -> str:
    return PROMPT.format(issue=truncate_tokens(issue.strip(), ISSUE_CAP), pack=pack_text,
                         hint_note=HINT_NOTE if hints else "")


def select(issue: str, pack_text: str, budget: int, model: str = LLM_MODEL, timeout: int = 900) -> dict:
    num_ctx = int(1.3 * (budget + ISSUE_CAP)) + 600
    body = {
        "model": model, "stream": False, "format": SCHEMA, "keep_alive": "30m",
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": build_prompt(issue, pack_text)}],
        "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": 80},
    }
    t = time.time()
    r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    try:
        locs = [int(x) for x in json.loads(j["message"]["content"]).get("locations", [])]
    except Exception:
        locs = []
    seen, out = set(), []
    for x in locs:
        if x not in seen:
            seen.add(x); out.append(x)
    return {"locations": out, "prompt_tokens": j.get("prompt_eval_count", 0),
            "completion_tokens": j.get("eval_count", 0), "seconds": time.time() - t, "num_ctx": num_ctx}
