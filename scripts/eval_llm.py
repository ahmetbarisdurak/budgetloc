"""Step 7: score the single-call LLM selection runs (results/llm/<split><tag>.jsonl) -> results/llm_<split><tag>.json

Final rankings are built from the model's picks and the retriever order in two ways:
    first : the picks, then the remaining candidates in retriever order
    fuse  : reciprocal-rank fusion of the two orders (weight chosen on validation; --fuse-weight)
"""
import argparse
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from budgetloc.api import load_params
from budgetloc.bench import load_cases
from budgetloc.config import RESULTS
from budgetloc.graph import FILE, FUNC
from budgetloc.metrics import acc_at_k, bootstrap_ci, mrr, paired_bootstrap_p
from budgetloc.rerank import load_model, rank_mode

KEYS = ("file_acc@1", "file_acc@3", "file_acc@5", "func_acc@1", "func_acc@5", "func_acc@10", "func_mrr")


def final_rankings(case, base, selected, how="first", w=1.0, k=10.0):
    snap = case.snap
    ret = [int(v) for v in base["ent_order"][:2000] if snap.kind[v] == FUNC]
    sel = list(dict.fromkeys(int(v) for v in selected if snap.kind[v] == FUNC))
    if how == "first" or not sel:
        seen = set(sel)
        funcs = sel + [v for v in ret if v not in seen]
    else:
        score = {v: 1.0 / (k + i) for i, v in enumerate(ret, start=1)}
        for i, v in enumerate(sel, start=1):
            score[v] = score.get(v, 0.0) + w / (k + i)
        funcs = sorted(score, key=lambda v: -score[v])
    file_node = snap.__dict__.get("_file_node")
    if file_node is None:
        file_node = snap.__dict__["_file_node"] = {int(snap.file_of[v]): int(v) for v in np.where(snap.kind == FILE)[0]}
    fret = [int(v) for v in base["file_order"][:50]]
    fsel = list(dict.fromkeys(file_node[int(snap.file_of[v])] for v in sel))
    if how == "first" or not fsel:
        fs = set(fsel)
        files = fsel + [v for v in fret if v not in fs]
    else:
        score = {v: 1.0 / (k + i) for i, v in enumerate(fret, start=1)}
        for i, v in enumerate(fsel, start=1):
            score[v] = score.get(v, 0.0) + w / (k + i)
        files = sorted(score, key=lambda v: -score[v])
    return funcs, files


def metrics(case, funcs, files):
    out = {f"file_acc@{k}": acc_at_k(files, case.gold_files, k) for k in (1, 3, 5)}
    out.update({f"func_acc@{k}": acc_at_k(funcs, case.gold_funcs, k) for k in (1, 5, 10)})
    out["func_mrr"] = mrr(funcs[:1000], case.gold_funcs)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="test")
    ap.add_argument("tag", nargs="?", default="")
    ap.add_argument("--fuse-weight", type=float, default=None, help="weight of the LLM order in the fused ranking")
    ap.add_argument("--sweep", action="store_true", help="print a sweep over fusion weights (validation only!)")
    a = ap.parse_args()
    P, extra = load_params()
    bundle = load_model()
    fw = a.fuse_weight if a.fuse_weight is not None else extra.get("llm_fuse_w", 2.0)
    recs = defaultdict(dict)
    for line in (RESULTS / "llm" / f"{a.split}{a.tag}.jsonl").read_text().splitlines():
        j = json.loads(line)
        recs[j["config"]][j["id"]] = j
    need = {i for rr in recs.values() for i in rr}
    cases = {c.inst["instance_id"]: c for c in load_cases(a.split) if c.inst["instance_id"] in need}
    base = defaultdict(dict)
    for cfg in recs:
        r = cfg.split("-")[0]
        for iid in recs[cfg]:
            if r not in base[iid]:
                c = cases[iid]
                base[iid][r] = rank_mode(c.snap, c.feats, P, r, bundle, inst_id=iid)
    out, per = {}, {}
    for cfg, rr in sorted(recs.items(), key=lambda kv: (kv[0].split("@")[0], int(kv[0].split("@")[1]))):
        ranker = cfg.split("-")[0]
        rows = []
        for iid, j in rr.items():
            c = cases[iid]
            b = base[iid][ranker]
            m = {"id": iid}
            for how in ("none", "first", "fuse"):
                funcs, files = final_rankings(c, b, [] if how == "none" else j["selected"], "first" if how != "fuse" else "fuse", fw)
                m.update({f"{how}/{k}": v for k, v in metrics(c, funcs, files).items()})
            pk = dict(zip(j["pack_nodes"], j["pack_fid"]))
            m.update({"prompt_tokens": j.get("prompt_tokens_est") or j["prompt_tokens"], "seconds": j["seconds"],
                      "prompt_eval_s": j.get("prompt_eval_s", 0.0), "eval_s": j.get("eval_s", 0.0),
                      "completion_tokens": j.get("completion_tokens", 0),
                      "pack_tokens": j["pack_tokens"], "n_items": len(j["pack_nodes"]),
                      "n_full": sum(f == 2 for f in j["pack_fid"]), "n_selected": len(j["selected"]),
                      "empty": float(not j["selected"]),
                      "cover_all": float(all(g in pk for g in c.gold_funcs)),
                      "cover_all_full": float(all(pk.get(g) == 2 for g in c.gold_funcs)),
                      "picked_all": float(c.gold_funcs <= set(j["selected"])),
                      "picked_any": float(bool(c.gold_funcs & set(j["selected"])))})
            rows.append(m)
        keys = [k for k in rows[0] if k != "id"]
        agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        for k in keys:
            if "/" in k or k.startswith(("cover", "picked", "empty")):
                agg[k] *= 100
        agg["n"] = len(rows)
        agg["ci"] = {k: [100 * x for x in bootstrap_ci([r[k] for r in rows])]
                     for k in ("first/func_acc@1", "first/func_acc@5", "first/func_acc@10", "fuse/func_acc@1",
                               "fuse/func_acc@5", "fuse/func_acc@10", "fuse/file_acc@1")}
        cov = [r for r in rows if r["cover_all"]]
        agg["picked_all_given_covered"] = 100 * float(np.mean([r["picked_all"] for r in cov])) if cov else 0.0
        out[cfg], per[cfg] = agg, {r["id"]: r for r in rows}
        g = lambda h: (f"file@1 {agg[h+'/file_acc@1']:5.1f} func@1 {agg[h+'/func_acc@1']:5.1f} @5 {agg[h+'/func_acc@5']:5.1f} "
                       f"@10 {agg[h+'/func_acc@10']:5.1f} mrr {agg[h+'/func_mrr']:5.1f}")
        print(f"{cfg:15s} n={agg['n']:3d} | no-LLM {g('none')} | LLM-first {g('first')} | fused {g('fuse')} | "
              f"cover {agg['cover_all']:5.1f} pick|cov {agg['picked_all_given_covered']:5.1f} "
              f"items {agg['n_items']:5.1f} prompt {agg['prompt_tokens']:6.0f} tok {agg['seconds']:5.1f}s", flush=True)
    if a.sweep:
        print("-- fusion-weight sweep (mean over configs of func Acc@1 / @5 / @10 / MRR and file Acc@1)")
        for w in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 1e6):
            acc = defaultdict(list)
            for cfg, rr in recs.items():
                r = cfg.split("-")[0]
                for iid, j in rr.items():
                    funcs, files = final_rankings(cases[iid], base[iid][r], j["selected"], "fuse", w)
                    for k, v in metrics(cases[iid], funcs, files).items():
                        acc[k].append(v)
            print(f"   w={w:<8g}", {k: round(100 * float(np.mean(v)), 1) for k, v in acc.items()})
    # paired tests between configurations at the same budget, on the common instances
    sig = {}
    cfgs = sorted(per)
    for i, x in enumerate(cfgs):
        for y in cfgs[i + 1:]:
            if x.split("@")[1] != y.split("@")[1]:
                continue
            common = sorted(set(per[x]) & set(per[y]))
            if len(common) < 20:
                continue
            sig[f"{x} vs {y}"] = {"n": len(common), **{
                k: {"delta": 100 * float(np.mean([per[x][i_][k] - per[y][i_][k] for i_ in common])),
                    "p": paired_bootstrap_p([per[x][i_][k] for i_ in common], [per[y][i_][k] for i_ in common])}
                for k in ("fuse/func_acc@1", "fuse/func_acc@5", "fuse/func_acc@10", "fuse/file_acc@1", "first/func_acc@1",
                          "first/func_acc@5", "first/func_acc@10")}}
    # LLM vs no LLM, per configuration
    vs_none = {cfg: {k: {"delta": 100 * float(np.mean([r[f"fuse/{k}"] - r[f"none/{k}"] for r in rows.values()])),
                         "p": paired_bootstrap_p([r[f"fuse/{k}"] for r in rows.values()], [r[f"none/{k}"] for r in rows.values()])}
                     for k in ("func_acc@1", "func_acc@5", "func_acc@10", "file_acc@1")} for cfg, rows in per.items()}
    (RESULTS / f"llm_{a.split}{a.tag}.json").write_text(json.dumps(
        {"configs": out, "significance": sig, "vs_no_llm": vs_none, "fuse_weight": fw}))
    (RESULTS / f"llm_{a.split}{a.tag}_per_instance.json").write_text(json.dumps(per))
