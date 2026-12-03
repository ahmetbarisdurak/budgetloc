"""BudgetLoc interactive demo.

    python app/server.py /path/to/python/repo            # index a local checkout
    python app/server.py --instance django__django-11099 # or a SWE-bench Lite snapshot
then open http://localhost:8765
"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from budgetloc.api import Localizer  # noqa: E402

HERE = Path(__file__).resolve().parent
LOC: Localizer = None
META = {}
LAST = {}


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
        elif self.path == "/api/meta":
            self._send(META)
        elif self.path.startswith("/api/source/"):
            v = int(self.path.rsplit("/", 1)[1])
            self._send({"node_id": LOC.snap.node_id[v], "source": LOC.snap.source(v)})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/localize":
            res = LOC.localize(req["query"], budget=int(req.get("budget", 4000)),
                               use_graph=bool(req.get("use_graph", True)),
                               budget_aware=bool(req.get("budget_aware", True)))
            LAST["pack"], LAST["query"] = res.pop("pack_obj"), req["query"]
            self._send(res)
        elif self.path == "/api/llm":
            if "pack" not in LAST:
                return self._send({"error": "run a query first"}, 400)
            try:
                self._send(LOC.llm_select(LAST["query"], LAST["pack"]))
            except Exception as e:  # Ollama not running, model missing, ...
                self._send({"error": str(e)}, 500)
        else:
            self._send({"error": "not found"}, 404)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?", help="path to a Python repository")
    ap.add_argument("--instance", help="SWE-bench instance id (uses the cached benchmark snapshot)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if a.instance:
        from budgetloc.data import load_instances
        inst = next(r for s in load_instances().values() for r in s if r["instance_id"] == a.instance)
        LOC = Localizer.from_git(inst["repo"], inst["base_commit"])
        META = {"title": f"{inst['repo']} @ {inst['base_commit'][:8]}", "example": inst["problem_statement"]}
    elif a.repo:
        LOC = Localizer.from_dir(a.repo)
        META = {"title": str(Path(a.repo).resolve()), "example": ""}
    else:
        ap.error("give a repository path or --instance")
    META["stats"] = {**LOC.snap.stats, "nodes": LOC.snap.n}
    print(f"indexed {META['title']}: {LOC.snap.n} nodes, {len(LOC.snap.edges)} edges")
    print(f"serving on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
