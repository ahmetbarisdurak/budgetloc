#!/bin/sh
# Start the interactive demo on http://localhost:8765 with the bundled example issues.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || ./setup.sh
# the tokenizer file shipped with the demo, so nothing has to be downloaded for it
[ -d data/cache/tiktoken ] && export TIKTOKEN_CACHE_DIR="$PWD/data/cache/tiktoken"
# if the embedding model is already on this machine, do not contact the model hub at all
[ -d "$HOME/.cache/huggingface/hub/models--Alibaba-NLP--gte-modernbert-base" ] && export HF_HUB_OFFLINE=1
exec .venv/bin/python app/server.py --demo --open "$@"
