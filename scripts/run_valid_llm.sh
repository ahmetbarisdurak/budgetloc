#!/bin/bash
# Validation runs of the LLM stage on the laptop (resumable; most important configurations first).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/run_llm.py --split valid --limit 96 --configs ppr-full@2000,ppr-mf@2000,ppr-sig@2000,ppr-mfg@2000,ppr-mf30@2000,ppr-mf70@2000
$PY scripts/run_llm.py --split valid --limit 96 --configs ppr-full@4000,ppr-mf@4000,ppr-sig@4000
$PY scripts/run_llm.py --split valid --limit 96 --configs ppr-full@1000,ppr-mf@1000,ppr-sig@1000
