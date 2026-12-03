# BudgetLoc — Budget-Aware Graph-Guided Code Localization

CENG7811 Applied NLP term project (Ahmet Barış Emre Durak, Abdülkadir Altay).

Given a GitHub issue (or any natural-language description of a bug) and a Python repository, BudgetLoc
ranks the files and functions that most likely need to be edited, and builds a *context pack* that fits
a user-chosen token budget so that a small, locally hosted LLM can make the final decision in one call.

```
issue ──► BM25 + dense + symbol mentions ──► personalized PageRank ──► multi-fidelity ──► local LLM
          (reciprocal rank fusion)            over the code graph       knapsack ≤ B       (1 call)
```

## Layout

| Path | What it is |
|---|---|
| `budgetloc/parse.py`, `graph.py` | AST parsing and the heterogeneous code graph (contains / imports / invokes / inherits / uses) |
| `budgetloc/retrieve.py`, `dense.py` | BM25 with code-aware tokens, embedding store, symbol-mention matcher, rank fusion |
| `budgetloc/expand.py` | personalized PageRank and the budget-aware (multi-fidelity) packer |
| `budgetloc/pipeline.py`, `api.py` | the ranking pipeline and the high-level `Localizer` |
| `budgetloc/llm.py` | single-call selection with a local model served by Ollama |
| `scripts/` | the experiment pipeline (see below) |
| `app/` | interactive demo (ranked locations + dependency graph) |
| `results/` | every number reported in the paper, as JSON |
| `report/` | LaTeX sources of the report (ACL style) |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy scipy torch sentence-transformers datasets tiktoken tqdm matplotlib unidiff requests
ollama pull qwen2.5-coder:7b        # only needed for the LLM stage
```

No NVIDIA GPU is required; everything in the paper was run on an Apple M4 laptop with 16 GB of memory.

## Interactive demo

```bash
.venv/bin/python app/server.py /path/to/any/python/repo      # then open http://localhost:8765
.venv/bin/python app/server.py --instance django__django-11099   # a SWE-bench Lite snapshot
```

Type a bug description, pick a token budget, and press **Localize**. The list shows the ranked functions and
whether each one entered the context pack in full (`FULL`), as a signature (`SIG`) or not at all (`OUT`);
the graph shows how they depend on each other. **Ask local LLM** sends the pack to the local model.

## Reproducing the experiments

```bash
bash data/clone_repos.sh                    # partial clones of the 12 SWE-bench Lite repositories
.venv/bin/python scripts/prepare.py         # dataset, sources, code graphs, gold locations   (~3 min)
.venv/bin/python scripts/embed.py           # embeddings of all code entities                 (~2 h on an M4)
.venv/bin/python scripts/features.py        # BM25 / dense / mention features per issue
.venv/bin/python scripts/tune.py            # hyper-parameters on the validation sample
.venv/bin/python scripts/evaluate.py        # retrieval, ablation and budget tables on SWE-bench Lite
.venv/bin/python scripts/run_llm.py --configs hyb-full@2000,gra-mf@2000     # LLM stage (resumable)
.venv/bin/python scripts/eval_llm.py
.venv/bin/python scripts/make_report_assets.py   # tables and figures for report/
```

## Python API

```python
from budgetloc.api import Localizer
loc = Localizer.from_dir("path/to/repo")
res = loc.localize("QuerySet.none() on combined queries returns all results", budget=4000)
for n in res["nodes"][:10]:
    print(n["rank"], n["node_id"], n["fidelity"])
```
