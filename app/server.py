"""BudgetLoc interactive demo.

    python app/server.py --demo                           # bundled example issues, switchable in the page
    python app/server.py /path/to/python/repo             # index a local checkout
    python app/server.py --instance django__django-11099  # one SWE-bench Lite snapshot
then open http://localhost:8765
"""
import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from budgetloc.api import Localizer  # noqa: E402
from budgetloc.config import DATA, LLM_MODEL, OLLAMA_URL  # noqa: E402

HERE = Path(__file__).resolve().parent
LOC: Localizer = None
META = {}
LAST = {}
EXAMPLES = []      # [{"id", "label"}] in --demo mode
INSTANCES = {}     # instance id -> benchmark record
LOADED = {}        # instance id -> Localizer, so switching back to an example is instant


def use_instance(iid: str):
    """Make a benchmark issue the active one: its repository snapshot, issue text and gold locations."""
    global LOC, META
    inst = INSTANCES[iid]
    if iid not in LOADED:
        LOADED[iid] = Localizer.from_git(inst["repo"], inst["base_commit"])
    LOC = LOADED[iid]
    gold_path = DATA / "gold.json"
    gold = json.loads(gold_path.read_text()).get(iid, {}).get("functions", []) if gold_path.exists() else []
    index = {name: v for v, name in enumerate(LOC.snap.node_id)}
    META = {"id": iid, "title": f"{inst['repo']} @ {inst['base_commit'][:8]}", "example": inst["problem_statement"],
            "gold": [index[g] for g in gold if g in index]}
    finish_meta()


def finish_meta():
    META["stats"] = {**LOC.snap.stats, "nodes": LOC.snap.n}
    META["examples"] = EXAMPLES
    LAST.clear()
    print(f"indexed {META['title']}: {LOC.snap.n} nodes, {len(LOC.snap.edges)} edges", flush=True)


def gold_ranks(order: list[int]) -> list[dict]:
    """Where the functions changed by the real fix sit in a ranking (None = not in the candidate pool)."""
    rank = {v: i + 1 for i, v in enumerate(order)}
    return [{"id": g, "node_id": LOC.snap.node_id[g], "rank": rank.get(g)} for g in META.get("gold", [])]


def warm_up_llm():
    """Ask Ollama to load the model now, so the first 'Ask local LLM' does not wait for it."""
    try:
        import requests
        requests.post(f"{OLLAMA_URL}/api/generate", json={"model": LLM_MODEL, "keep_alive": "30m"}, timeout=120)
        print("local LLM ready", flush=True)
    except Exception as e:
        print(f"warning: Ollama is not reachable ({type(e).__name__}); 'Ask local LLM' will not work "
              f"until `ollama serve` is running", flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send((HERE / "index.html").read_bytes(), ctype="text/html; charset=utf-8")
        elif self.path == "/cytoscape.min.js" and (HERE / "cytoscape.min.js").exists():
            self._send((HERE / "cytoscape.min.js").read_bytes(), ctype="application/javascript")
        elif self.path == "/api/meta":
            self._send(META)
        elif self.path.startswith("/api/source/"):
            v = int(self.path.rsplit("/", 1)[1])
            self._send({"node_id": LOC.snap.node_id[v], "source": LOC.snap.source(v)})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/load":
            if req.get("id") not in INSTANCES:
                return self._send({"error": "unknown example"}, 404)
            use_instance(req["id"])
            self._send(META)
        elif self.path == "/api/localize":
            # A browser text box drops carriage returns, and the embedding of the issue changes with them.
            # If the text is the unedited example, use the stored issue so the demo matches the evaluation.
            example = META.get("example", "")
            if req["query"].replace("\r\n", "\n") == example.replace("\r\n", "\n"):
                req["query"] = example
            res = LOC.localize(req["query"], budget=int(req.get("budget", 4000)),
                               use_graph=bool(req.get("use_graph", True)),
                               budget_aware=bool(req.get("budget_aware", True)))
            LAST.update(pack=res.pop("pack_obj"), order=res["order"], query=req["query"])
            res["gold"] = gold_ranks(LAST["order"])
            self._send(res)
        elif self.path == "/api/llm":
            if "pack" not in LAST:
                return self._send({"error": "run a query first"}, 400)
            try:
                out = LOC.llm_select(LAST["query"], LAST["pack"], LAST["order"])
            except Exception as e:  # Ollama not running, model missing, ...
                return self._send({"error": str(e)}, 500)
            out["gold"] = gold_ranks(out["fused"])
            self._send(out)
        else:
            self._send({"error": "not found"}, 404)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", help="path to a Python repository")
    ap.add_argument("--instance", help="SWE-bench instance id (uses the cached benchmark snapshot)")
    ap.add_argument("--demo", action="store_true", help="serve the bundled example issues (app/examples.json)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args()
    if a.demo or a.instance:
        from budgetloc.data import load_instances
        INSTANCES = {r["instance_id"]: r for s in load_instances().values() for r in s}
        ids = [a.instance] if a.instance else json.loads((HERE / "examples.json").read_text())
        if a.demo:
            EXAMPLES = [{"id": i, "label": f"{i}: {INSTANCES[i]['problem_statement'].strip().splitlines()[0][:70]}"}
                        for i in ids]
        use_instance(ids[0])
    elif a.repo:
        LOC = Localizer.from_dir(a.repo)
        META = {"title": str(Path(a.repo).resolve()), "example": "", "gold": []}
        finish_meta()
    else:
        ap.error("give a repository path, --instance or --demo")
    from budgetloc.dense import encode
    encode(["warm up"], batch_size=1)   # load the embedding model before the first query
    threading.Thread(target=warm_up_llm, daemon=True).start()
    print(f"serving on http://localhost:{a.port}", flush=True)
    if a.open:
        import webbrowser
        threading.Timer(1.0, webbrowser.open, [f"http://localhost:{a.port}"]).start()
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
