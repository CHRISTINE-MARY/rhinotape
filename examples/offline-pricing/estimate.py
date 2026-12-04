"""Check a custom model's estimated cost without making an API call."""

from math import isclose

from rhinotape.pricing import estimate_cost_usd


def main() -> None:
    estimate = estimate_cost_usd(
        "rhinotape-demo-private-model",
        input_tokens=7_000,
        output_tokens=500,
        cached_input_tokens=2_000,
        cache_creation_tokens=1_000,
    )
    expected = 0.016
    if not isclose(estimate, expected, rel_tol=0.0, abs_tol=1e-12):
        raise SystemExit(
            f"Expected USD {expected:.6f}, got USD {estimate:.6f}. "
            "Set RHINOTAPE_PRICING_FILE to examples/offline-pricing/pricing.json."
        )
    print(f"Estimated cost: USD {estimate:.6f}")


if __name__ == "__main__":
    main()
