"""Build the demonstration archive: the code, the data, a small pre-built index for the example issues
(app/examples.json) and whatever is in presentation/.

    .venv/bin/python scripts/make_demo_zip.py            # -> ../2835700_ahmet_baris_emre_durak.zip
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from budgetloc.config import CACHE, ROOT  # noqa: E402
from budgetloc.data import load_instances  # noqa: E402
from budgetloc.dense import EmbStore, text_key  # noqa: E402
from budgetloc.graph import SNAP_DIR, SNAP_VERSION, snapshot_from_git  # noqa: E402
from budgetloc.parse import _cache_path  # noqa: E402

SKIP = ("report/",)   # the report is handed in separately


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="2835700_ahmet_baris_emre_durak")
    ap.add_argument("--out", default=str(ROOT.parent))
    a = ap.parse_args()
    stage = Path(tempfile.mkdtemp())
    root = stage / a.name

    # 1. every file of the project that is not git-ignored (so no .venv, no full caches, no cloned repos)
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    files = [f for f in listed if not f.startswith(SKIP) and (ROOT / f).is_file()]
    for f in files:
        copy(ROOT / f, root / f)

    # 2. the index of the example issues: snapshot, parsed files and only the embeddings they need
    inst = {r["instance_id"]: r for s in load_instances().values() for r in s}
    vecs: dict[str, dict[bytes, np.ndarray]] = {}
    for iid in json.loads((ROOT / "app" / "examples.json").read_text()):
        r = inst[iid]
        snap = snapshot_from_git(r["repo"], r["base_commit"])
        pkl = SNAP_DIR / f"v{SNAP_VERSION}" / f"{r['repo'].replace('/', '__')}@{r['base_commit'][:12]}.pkl"
        copy(pkl, root / pkl.relative_to(ROOT))
        for sha in snap.shas:
            copy(_cache_path(sha), root / _cache_path(sha).relative_to(ROOT))
        keys = [text_key(snap.embed_text(v)) for v in range(snap.n)]
        store = EmbStore(r["repo"])
        missing = sum(k not in store for k in keys)
        assert missing == 0, f"{iid}: {missing} embeddings are not in the cache, run scripts/embed.py first"
        vecs.setdefault(r["repo"], {}).update(zip(keys, store.get(keys)))
        print(f"  {iid}: {snap.n} nodes, {len(snap.shas)} files")
    for repo, d in vecs.items():
        out = root / (CACHE / "emb" / repo.replace("/", "__") / "shard_00000.npz").relative_to(ROOT)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, keys=np.frombuffer(b"".join(d), dtype=np.uint8).reshape(len(d), 16),
                 vecs=np.stack(list(d.values())).astype(np.float32))

    # 3. the tokenizer file tiktoken would otherwise download
    for p in (Path(tempfile.gettempdir()) / "data-gym-cache").glob("*"):
        copy(p, root / "data" / "cache" / "tiktoken" / p.name)

    # 4. the presentation
    slides = [f for f in listed if f.startswith("presentation/")]
    print(f"presentation: {', '.join(slides) if slides else 'NOT FOUND - put the slides in presentation/ and run again'}")

    archive = shutil.make_archive(str(Path(a.out) / a.name), "zip", stage, a.name)
    n = sum(1 for p in root.rglob("*") if p.is_file())
    print(f"{archive}: {Path(archive).stat().st_size / 1e6:.1f} MB, {n} files")
    shutil.rmtree(stage)
