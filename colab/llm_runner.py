"""Stand-alone runner for the LLM selection stage (no project code needed; only `requests`).

Reads prompts exported by `scripts/run_llm.py --export` (JSON lines, optionally gzipped), sends each one to an
Ollama server exactly once, and appends the answers to an output JSONL file. The run is resumable.

    python llm_runner.py prompts.jsonl.gz responses.jsonl [--model qwen2.5-coder:7b] [--url http://localhost:11434]
"""
import argparse
import gzip
import json
import os
import time

import requests

SCHEMA = {"type": "object", "required": ["locations"],
          "properties": {"locations": {"type": "array", "items": {"type": "integer"}, "maxItems": 10}}}


def ask(url, model, system, prompt, num_ctx, timeout=1800):
    body = {"model": model, "stream": False, "format": SCHEMA, "keep_alive": "60m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "seed": 0, "num_ctx": num_ctx, "num_predict": 80}}
    t = time.time()
    r = requests.post(f"{url}/api/chat", json=body, timeout=timeout)
    r.raise_for_status()
    j = r.json()
    content = j["message"]["content"]
    try:
        locs = [int(x) for x in json.loads(content).get("locations", [])]
    except Exception:
        locs = []
    locs = list(dict.fromkeys(locs))
    return {"locations": locs, "raw": content[:300], "prompt_tokens": j.get("prompt_eval_count", 0),
            "completion_tokens": j.get("eval_count", 0), "seconds": time.time() - t,
            "load_s": j.get("load_duration", 0) / 1e9, "prompt_eval_s": j.get("prompt_eval_duration", 0) / 1e9,
            "eval_s": j.get("eval_duration", 0) / 1e9, "num_ctx": num_ctx, "model": model}


def read_jobs(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts")
    ap.add_argument("out")
    ap.add_argument("--model", default="qwen2.5-coder:7b")
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--limit", type=int, default=None, help="only the first N issues")
    ap.add_argument("--configs", default=None, help="comma-separated subset of configurations")
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            j = json.loads(line)
            done.add((j["id"], j["config"]))
    only = set(a.configs.split(",")) if a.configs else None
    jobs = [j for j in read_jobs(a.prompts) if only is None or j["config"] in only]
    if a.limit:
        ids = list(dict.fromkeys(j["id"] for j in jobs))[:a.limit]
        jobs = [j for j in jobs if j["id"] in set(ids)]
    todo = [j for j in jobs if (j["id"], j["config"]) not in done]
    print(f"{len(jobs)} prompts, {len(todo)} to run -> {a.out}", flush=True)
    t0, n = time.time(), 0
    with open(a.out, "a") as f:
        for j in todo:
            try:
                res = ask(a.url, a.model, j["system"], j["prompt"], j["num_ctx"])
            except Exception as e:  # keep going; the run is resumable
                print("ERROR", j["id"], j["config"], repr(e)[:200], flush=True)
                continue
            rec = {k: v for k, v in j.items() if k not in ("system", "prompt")}
            rec.update(res)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            if n % 25 == 0:
                el = time.time() - t0
                print(f"[{el/60:6.1f} min] {n}/{len(todo)}  {el/n:.1f} s/call  "
                      f"eta {(len(todo)-n)*el/n/60:.0f} min", flush=True)
    print(f"done: {n} calls in {(time.time()-t0)/60:.1f} min")
