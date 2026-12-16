# Claim verification with Wikidata

This directory contains the code for the graph stage and the results of an experiment on 200 Factcheck-Bench claims. The code requires Python 3.11 or later and runs without additional packages. Run all commands from the `prototype` directory.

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
