# FactRoute

FactRoute is a research prototype for checking factual claims in large language model (LLM) answers. It checks each claim against Wikidata first and searches the web when the graph cannot resolve it. The research goal is to use fewer web searches than a web-only pipeline while matching or improving its macro-F1 on the same claims.

## How it works

1. Extract atomic claims from an LLM answer or accept claims directly from the command line.
2. Map each claim to a Wikidata property and link its entities. The graph verifier checks applicable statements and can follow administrative location chains. With `--graph-repair`, the model can propose an alternative way to verify an unresolved claim against Wikidata.
3. In hybrid mode, send unresolved claims to Tavily and classify them using the returned passages. A web verdict of `SUPPORTED` or `REFUTED` requires a quote that matches a retrieved passage.

The verdict for each claim is `SUPPORTED`, `REFUTED`, or `NEI` (not enough information). The JSON output includes the verdict, its explanation, available evidence, and request counts for the run.

## Quick start

Use Python 3.11 or later. No additional Python packages are required. From the repository root, run the offline demo with fixed API responses.

```bash
cd prototype
python -m factcheck_research.prototype --demo
```

The demo exercises the hybrid pipeline and needs no API keys or network access. To inspect the available options, run `python -m factcheck_research.prototype --help` from the same directory.

## Verify a claim

Use `--claim` for an individual claim. Repeat the flag to check several claims or use `--answer-file` for a UTF-8 file containing an LLM answer. Pass the original question with `--question` to give the extractor more context.

| Mode | Evidence sources | Required environment variables for live runs |
| --- | --- | --- |
| `hybrid` (default) | Wikidata, with web search for unresolved claims | `WIKIDATA_USER_AGENT`, `TAVILY_API_KEY` |
| `graph-only` | Wikidata | `WIKIDATA_USER_AGENT` |
| `web-only` | Web search for every claim | `TAVILY_API_KEY` |

Set `WIKIDATA_USER_AGENT` to your application name and contact information. The default `llama.cpp` backend uses a local model server. The following example assumes Ollama is running locally with `qwen3:4b-instruct` available.

```bash
python -m factcheck_research.prototype --mode graph-only \
  --llama-url http://127.0.0.1:11434/v1 --model qwen3:4b-instruct \
  --claim "Ada Lovelace was born in 1815."
```

To use OpenAI, set `OPENAI_API_KEY` and pass `--backend openai --model MODEL_NAME`.

## Reproduce the pilot results

Run `python evaluate.py` from `prototype` to recompute the metrics from the saved verdicts for 200 Factcheck-Bench claims. In configuration v4 with reanalysis, Wikidata resolved 13 of 200 claims (6.5% coverage), with a macro-F1 of 0.07975. The pilot measures the Wikidata stage. The hybrid comparison against web-only verification remains a research goal.

- [Prototype documentation](prototype/README.md) explains the dataset, verdict columns, and metric definitions.
- [Saved verdicts](prototype/results.csv) contain the gold labels and predictions for each claim.
- [Model usage](prototype/usage.csv) records model calls and available token counts by stage.
