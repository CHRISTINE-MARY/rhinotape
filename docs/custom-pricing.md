# Custom model pricing

Set `RHINOTAPE_PRICING_FILE` to a JSON file to add a model or override a
built-in rate. The [example file](../examples/offline-pricing/pricing.json)
uses a fictional model and rates in USD per million tokens:

- `input_per_million` and `output_per_million` are required.
- `cached_input_per_million` and `cache_write_per_million` are optional.
  When a cache rate is omitted, those tokens use the normal input rate.
- For the same model key, a `custom_pricing` entry passed to Python takes
  precedence over the file, which takes precedence over the built-in rate.

## Run the offline example

From the repository root, after `uv sync`:

```bash
RHINOTAPE_PRICING_FILE=examples/offline-pricing/pricing.json \
  uv run --offline --no-sync python examples/offline-pricing/estimate.py
```

The example calls the estimator directly with fixed token counts. It needs no
API key or network and prints `Estimated cost: USD 0.016000`.

| Component | Tokens | USD per million | Cost (USD) |
| --- | ---: | ---: | ---: |
| Regular input | 4,000 | 2.00 | 0.008 |
| Cache read | 2,000 | 0.50 | 0.001 |
| Cache write | 1,000 | 3.00 | 0.003 |
| Output | 500 | 8.00 | 0.004 |
| **Total** | | | **0.016** |

The 7,000 input tokens already include the cache reads and writes. Do not add
the cache counts again. This is an estimate based on the configured rates, not
a provider invoice. An unmatched model returns zero from the estimator; zero
alone does not prove that a call was free.
