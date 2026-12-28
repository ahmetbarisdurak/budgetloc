# Running the demonstration

Requirements on the machine: Python 3.12 (or [uv](https://docs.astral.sh/uv/), which fetches it),
and [Ollama](https://ollama.com) with the model `qwen2.5-coder:7b` (`ollama pull qwen2.5-coder:7b`).
The embedding model `Alibaba-NLP/gte-modernbert-base` (0.6 GB) is downloaded on first use if it is not
already in the Hugging Face cache.

```bash
./setup.sh        # once: creates .venv and installs requirements.txt
./run_demo.sh     # starts the server and opens http://localhost:8765
```

On Windows the same two steps are `setup.bat` and `run_demo.bat` (double-click them, or run them in a
Command Prompt opened in this folder). The Windows scripts were written on macOS and have not been run on
a Windows machine yet.

The archive contains a pre-built index (code graph and embeddings) for the seven example issues in
`app/examples.json`, so they load in a few seconds. They are SWE-bench Lite test issues from five
repositories.

In the page:

1. choose an **Example issue** (or type your own description of a bug in that repository);
2. set the **Token budget** and press **Localize**: the list is the ranking after fusion and graph
   expansion; `FULL` / `SIG` / `OUT` say whether a function is in the context pack with its full source,
   with its signature only, or not at all. The **Context pack** tab shows the exact text the model will
   read (green = full source, amber = signature), and the two-colour bar how the budget is split;
3. press **Ask local LLM**: one call to the local model, whose picks (`LLM` tag, purple halo in the graph)
   are fused with the ranking; the arrows next to the ranks show what moved;
4. tick **show ground truth** to see where the function changed by the real fix ended up (`GOLD` tag,
   star in the graph);
5. click a location to read its source and to highlight it with its direct neighbours in the graph.

Changing the budget or a check box after a result runs the query again; the arrows then compare with
the previous run. The two check boxes switch off graph expansion and multi-fidelity packing, to compare with the baselines.

Any other Python repository can be indexed on the spot (embedding takes roughly a minute per thousand
functions on a laptop):

```bash
.venv/bin/python app/server.py /path/to/a/python/repository
```

`README.md` describes the code and how to reproduce the experiments from scratch; those need the full
caches, which `scripts/prepare.py` and `scripts/embed.py` rebuild.
