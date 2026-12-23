# FactRoute prototype

[Руководство по запуску](RUN.md) covers the optional NLI verifier, extraction prompts, full experiment and offline evaluation. The original CLI defaults and paper commands below are preserved.

This directory contains graph, web and routed verification experiments on 200 Factcheck-Bench claims. The graph and web stages and offline score replay require only Python 3.11 or later. Live routed inference uses optional packages. Run all commands from the `prototype` directory.

## Reproducing the paper's results

```bash
python evaluate.py
```

The script reads `results.csv` and reports the metrics from Tables 3 and 4. Columns v1–v4 contain the initial verdicts. The `_repeat` suffix marks the final verdict after reanalysis. Coverage is the share of claims labeled `SUPPORTED` or `REFUTED`. For macro-F1, an `NEI` verdict counts as a false negative for the claim's gold class.

The `v3_reason` and `v4_reason` columns describe why the initial verdict was `NEI`. The code `no_property` means that no property was assigned, `linking` means that linking failed, and `no_match` means that no matching statement or chain was found.

The identifier `st4:0007` refers to the seventh nonempty line of the [Factcheck-Bench subtask 4 file](https://github.com/yuxiaw/Factcheck-GPT/blob/a9e6a04a953ad880806529c504a679dd1ad06528/subtasks/subtask4_claim_factuality.jsonl). The `gold` column contains the reference labels from that file. The sample contains 150 true claims and 50 false claims.

The `usage.csv` file reports model calls and token usage by stage (Table 5). Token counts were unavailable for v1 and v2. For v4, the linking totals combine both stages.

## Running the prototype

The offline demo uses fixed service responses from `prototype_example.py`.

```bash
python -m factcheck_research.prototype --demo --mode graph-only
```

To verify an individual claim, use a local model server with a compatible API and access to Wikidata. Set the `WIKIDATA_USER_AGENT` environment variable to include your application name and contact information. The following command uses a local Ollama server with the model already loaded.

```bash
python -m factcheck_research.prototype --mode graph-only --backend llama.cpp --llama-url http://127.0.0.1:11434/v1 --model qwen3:4b-instruct --claim "Ada Lovelace was born in 1815."
```

Add `--graph-repair` to reanalyze a claim after an `NEI` verdict. The prototype prints its results as JSON.

This directory contains the latest version of the prototype. The saved verdicts allow comparisons between historical configurations. Wikidata statements and model responses may differ on a new run.

## Hybrid search

Set `WIKIDATA_USER_AGENT` as above. With Ollama running, try

```bash
python -m factcheck_research.prototype --mode hybrid --search-provider wikipedia --llama-url http://127.0.0.1:11434/v1 --claim "Ada Lovelace was born in 1815." --claim "The Eiffel Tower is 500 metres tall."
python -m unittest -v test_hybrid
```

In hybrid mode a decisive Wikidata result skips search. A missing mapping or NEI triggers retrieval. The English release-order guard defers phrases such as “first studio album” when a performer, release date or generic triple would omit the ordering condition. This heuristic does not detect every partial mapping. Use `--mode web-only` for direct retrieval on all claims.

The Wikipedia provider sends normalized English keywords to the MediaWiki API and retrieves up to four introductions in one request. It drops common words and numbers to avoid requiring a possibly wrong value. This can hurt ambiguous titles and names containing digits. The default Tavily provider sends the original claim and needs `TAVILY_API_KEY`. Neither provider silently switches to the other.

The model sees up to 1,400 characters per source. Evidence quotes must match retrieved text after whitespace normalization. Missing explicit numbers or English number words from zero to twelve downgrade support to NEI. Refutations may cite different numbers. This check can reject valid paraphrases and cannot establish semantic entailment. Empty results yield NEI. Web API failures stop the run with an error.

Inspect `web_searches` for queries and candidate URLs, `claims[].evidence` for matching quotes, and `counts` for calls. Source `web` can indicate no graph mapping, while `kg+web` includes a recorded graph attempt.

## Classifier-guided verification

For new English claims, install the optional CPU inference dependencies in a Python 3.12 environment. The encoder loads once per process. The first run downloads a pinned MiniLM model and tokenizer unless you pass a populated directory with `--encoder`. The shipped NumPy weights were trained on all 200 pilot claims.

```bash
python -m pip install -r factcheck_research/claim_router/requirements.txt
python -m factcheck_research.prototype --mode routed --search-provider wikipedia --llama-url http://127.0.0.1:11434/v1 --claim "The railway station opened in 1927."
python compare_modes.py
```

In routed mode the classifier predicts the evidence type, logged as `predicted_type`. A rule candidate enters the standard graph-first hybrid. Compound and text predictions go directly to search. Every factual verdict still requires a verifier. Set the same Wikimedia User-Agent as above. The default demo uses fixtures. With routed mode even a demo runs the real classifier.

The last command replays four policies from [comparison.csv](comparison.csv) without network access. The file contains branch outputs and usage, plus held-out MLP predictions from five answer-disjoint folds (seed 42). The replay never uses the full-data weights to score training examples. Each stage was collected once per claim with Qwen3 4B, no graph repair and English Wikipedia leads. Shared stage outputs keep the comparison paired. The seconds column sums observed API durations, plus warm classifier time for routed mode, excluding queues, deliberate pauses and failed attempts discarded before a successful retry. These are service-time estimates, not wall-clock benchmarks. Results from the earlier graph-only pilot remain in results.csv.
