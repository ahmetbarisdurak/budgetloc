"""Step 6: single-call LLM selection over budgeted context packs (local model served by Ollama).

Configurations are named  <ranker>-<packing>@<budget>:
    ranker  : hyb = fused first stage,  ppr = + personalised PageRank,  rr = + graph-aware re-ranker
    packing : full = top-ranked functions with full source (the usual baseline)
              sig  = signatures only
              mf   = budget-aware multi-fidelity packing (ours);  mfNN sets beta = NN/100
              a trailing "g" (mfg, fullg) adds one line of call relations per candidate

Three ways to use it:
    run_llm.py --configs A,B                 run against the local Ollama server (resumable)
    run_llm.py --configs A,B --export F.gz   only write the prompts (to run elsewhere with colab/llm_runner.py)
    run_llm.py --merge responses.jsonl       import answers produced by colab/llm_runner.py
Results live in results/llm/<split><tag>.jsonl. Calls for the same issue are issued back-to-back so that the
server can reuse the cached issue prefix.
"""
import argparse
import gzip
import json
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.api import load_params, rank_prior
from budgetloc.bench import load_cases
from budgetloc.config import LLM_MODEL, RESULTS
from budgetloc.expand import pack_budget_aware, pack_rank_order, pack_with_hints, render_pack
from budgetloc.llm import ISSUE_CAP, SYSTEM, build_prompt
from budgetloc.pipeline import top_functions
from budgetloc.rerank import load_model, rank_mode
from budgetloc.text import count_tokens

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "colab"))
from llm_runner import ask  # noqa: E402

POOL = 300


def make_pack(case, order, packing, budget, extra):
    """packing: full | sig | mf | mfNN (beta = NN/100); a trailing "g" adds dependency hints (e.g. mfg)."""
    order = top_functions(case.snap, order, POOL)
    hints = packing != "sig" and packing.endswith("g")
    kind = packing[:-1] if hints else packing

    def build(b):
        if kind == "full":
            return pack_rank_order(case.snap, order, b)
        if kind == "sig":
            return pack_rank_order(case.snap, order, b, fidelity=1)
        beta = int(kind[2:]) / 100 if len(kind) > 2 else extra["beta"]
        return pack_budget_aware(case.snap, order, rank_prior(len(order), extra["prior"]), b, beta)

    return (pack_with_hints(case.snap, build, budget) if hints else build(budget)), hints


def jobs_for(cases, cfgs, P, extra, bundle, skip=frozenset()):
    num_ctx = int(1.3 * (max(c[2] for c in cfgs) + ISSUE_CAP)) + 600
    for case in cases:
        iid = case.inst["instance_id"]
        todo = [c for c in cfgs if (iid, f"{c[0]}-{c[1]}@{c[2]}") not in skip]
        orders = {r: rank_mode(case.snap, case.feats, P, r, bundle, inst_id=iid)["ent_order"] for r in {c[0] for c in todo}}
        for r, p, b in todo:
            pack, hints = make_pack(case, orders[r], p, b, extra)
            text, num2node = render_pack(case.snap, pack, hints=hints)
            prompt = build_prompt(case.inst["problem_statement"], text, hints=hints)
            yield {"id": iid, "config": f"{r}-{p}@{b}", "pack_nodes": pack.nodes, "pack_fid": pack.fidelity,
                   "pack_tokens": pack.tokens, "prompt_tokens_est": count_tokens(SYSTEM) + count_tokens(prompt),
                   "num_ctx": num_ctx, "system": SYSTEM, "prompt": prompt}


def to_record(job, res):
    rec = {k: v for k, v in job.items() if k not in ("system", "prompt")}
    rec.update(res)
    nodes = rec["pack_nodes"]
    rec["selected"] = [nodes[k - 1] for k in rec["locations"] if 1 <= k <= len(nodes)]
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--configs", default="hyb-full@2000,hyb-mf@2000")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--tag", default="")
    ap.add_argument("--export", default=None)
    ap.add_argument("--merge", default=None)
    a = ap.parse_args()
    out_dir = RESULTS / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{a.split}{a.tag}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            j = json.loads(line)
            done.add((j["id"], j["config"]))

    if a.merge:
        # one response file may hold both splits: keep only the issues of --split
        from budgetloc.config import DATA
        ids = {r["instance_id"] for r in json.loads((DATA / "instances.json").read_text())[a.split]}
        n = 0
        with open(out_path, "a") as f:
            for line in open(a.merge):
                j = json.loads(line)
                if j["id"] not in ids or (j["id"], j["config"]) in done:
                    continue
                j["host"] = "t4"  # records without this field were produced on the laptop
                nodes = j["pack_nodes"]
                j["selected"] = [nodes[k - 1] for k in j["locations"] if 1 <= k <= len(nodes)]
                f.write(json.dumps(j) + "\n")
                done.add((j["id"], j["config"]))
                n += 1
        print(f"merged {n} records into {out_path}")
        sys.exit()

    cfgs = []
    for c in a.configs.split(","):
        rp, b = c.split("@")
        r, p = rp.split("-")
        cfgs.append((r, p, int(b)))
    P, extra = load_params()
    bundle = load_model()
    cases = [c for c in load_cases(a.split) if c.gold_funcs][:a.limit]

    if a.export:
        n = 0
        with gzip.open(a.export, "wt", encoding="utf-8") as f:
            for job in jobs_for(cases, cfgs, P, extra, bundle, done):
                f.write(json.dumps(job) + "\n")
                n += 1
        print(f"exported {n} prompts ({len(cases)} issues x {len(cfgs)} configs) -> {a.export}")
        sys.exit()

    print(f"{len(cases)} issues x {len(cfgs)} configs -> {out_path}", flush=True)
    t0, n_calls = time.time(), 0
    with open(out_path, "a") as f:
        for job in jobs_for(cases, cfgs, P, extra, bundle, done):
            try:
                res = ask("http://localhost:11434", a.model, job["system"], job["prompt"], job["num_ctx"])
            except Exception as e:
                print("ERROR", job["id"], job["config"], repr(e)[:200], flush=True)
                continue
            f.write(json.dumps(to_record(job, res)) + "\n")
            f.flush()
            n_calls += 1
            if n_calls % 20 == 0:
                el = time.time() - t0
                print(f"[{el/60:6.1f} min] {n_calls} calls, {el/n_calls:.1f} s/call", flush=True)
    print("done", (time.time() - t0) / 60, "min")
