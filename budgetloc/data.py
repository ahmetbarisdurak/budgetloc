"""SWE-bench Lite test set, a disjoint validation sample, and gold-location extraction."""
from __future__ import annotations

import json
import os
import random
import subprocess
from collections import defaultdict

from unidiff import PatchSet

from .config import DATA
from .gitio import is_test_path, list_py_files, repo_git_dir
from .graph import CLASS, FILE, FUNC, Snapshot

INST_FILE = DATA / "instances.json"
N_VALID = 100


def load_instances() -> dict[str, list[dict]]:
    """{'test': SWE-bench Lite (300), 'valid': 100 SWE-bench instances not in Lite}."""
    if INST_FILE.exists():
        return json.loads(INST_FILE.read_text())
    from datasets import load_dataset
    keep = ("instance_id", "repo", "base_commit", "problem_statement", "patch")
    lite = [{k: r[k] for k in keep} for r in load_dataset("princeton-nlp/SWE-bench_Lite", split="test")]
    lite_ids = {r["instance_id"] for r in lite}
    full = [{k: r[k] for k in keep} for r in load_dataset("princeton-nlp/SWE-bench", split="test")
            if r["instance_id"] not in lite_ids]
    # stratified by repository, proportional to the Lite distribution
    rng = random.Random(0)
    by_repo = defaultdict(list)
    for r in full:
        by_repo[r["repo"]].append(r)
    lite_count = defaultdict(int)
    for r in lite:
        lite_count[r["repo"]] += 1
    valid = []
    for repo, cnt in sorted(lite_count.items()):
        k = max(1, round(cnt * N_VALID / len(lite)))
        pool = sorted(by_repo[repo], key=lambda r: r["instance_id"])
        valid.extend(rng.sample(pool, min(k, len(pool))))
    out = {"test": lite, "valid": valid}
    INST_FILE.write_text(json.dumps(out))
    return out


def fetch_missing_blobs(repo: str, commits: list[str]) -> int:
    """Partial clones lack blobs: fetch every non-test .py blob of the given commits in one batch."""
    git_dir = repo_git_dir(repo)
    need = set()
    for c in commits:
        for path, sha in list_py_files(git_dir, c):
            if not is_test_path(path):
                need.add(sha)
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    out = subprocess.run(["git", "--git-dir", str(git_dir), "cat-file", "--batch-check"],
                         input="\n".join(sorted(need)) + "\n", capture_output=True, text=True, env=env).stdout
    missing = [l.split()[0] for l in out.splitlines() if l.endswith("missing")]
    for i in range(0, len(missing), 4000):
        chunk = missing[i:i + 4000]
        for attempt in range(5):
            r = subprocess.run(
                ["git", "--git-dir", str(git_dir), "-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin",
                 "--no-tags", "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none", "--stdin"],
                input="\n".join(chunk) + "\n", capture_output=True, text=True)
            if r.returncode == 0:
                break
        else:
            raise RuntimeError(f"blob fetch failed for {repo}: {r.stderr[-500:]}")
    return len(missing)


def patch_edits(patch: str) -> dict[str, dict]:
    """Per modified source file: old-file lines that were changed, and insertion anchors."""
    out = {}
    for pfile in PatchSet(patch):
        if pfile.is_added_file or not pfile.source_file.endswith(".py"):
            continue
        path = pfile.source_file[2:] if pfile.source_file.startswith("a/") else pfile.source_file
        mod, ins = set(), set()
        for hunk in pfile:
            prev = hunk.source_start - 1
            pending = False
            for line in hunk:
                if line.is_added:
                    pending = True
                    continue
                if pending:   # an insertion sits between old lines `prev` and `line.source_line_no`
                    ins.add((prev, line.source_line_no))
                    pending = False
                if line.is_removed:
                    mod.add(line.source_line_no)
                prev = line.source_line_no
            if pending:
                ins.add((prev, prev + 1))
        out[path] = {"mod": sorted(mod), "ins": sorted(ins)}
    return out


def gold_locations(snap: Snapshot, patch: str) -> dict:
    """Map a gold patch onto graph nodes: gold files and gold entities (innermost function/class)."""
    f2i = {f: i for i, f in enumerate(snap.files)}
    by_file = defaultdict(list)
    for v in range(snap.n):
        if snap.kind[v] != FILE:
            by_file[int(snap.file_of[v])].append(v)
    file_nodes = {int(snap.file_of[v]): v for v in range(snap.n) if snap.kind[v] == FILE}
    gold_files, gold_ents, missing_files = set(), set(), []
    module_level = False
    for path, ed in patch_edits(patch).items():
        if path not in f2i:
            missing_files.append(path)
            continue
        fi = f2i[path]
        gold_files.add(file_nodes[fi])
        ents = by_file[fi]

        def innermost(lo: int, hi: int):
            best = None
            for v in ents:
                if snap.start[v] <= lo and hi <= snap.end[v]:
                    if best is None or (snap.end[v] - snap.start[v]) < (snap.end[best] - snap.start[best]):
                        best = v
            return best

        hits = [innermost(l, l) for l in ed["mod"]] + [innermost(max(a, 1), b) if a >= 1 else None
                                                       for a, b in ed["ins"]]
        for v in hits:
            if v is None:
                module_level = True
            else:
                gold_ents.add(v)
    return {
        "files": sorted(gold_files), "entities": sorted(gold_ents),
        "functions": sorted(v for v in gold_ents if snap.kind[v] == FUNC),
        "missing_files": missing_files, "module_level": module_level,
    }
