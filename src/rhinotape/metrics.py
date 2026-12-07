"""Prometheus / OpenMetrics telemetry exporter for rhinotape sessions and cassettes."""

from __future__ import annotations

import math
import threading
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from rhinotape.cassette import Cassette, iter_cassette_files
from rhinotape.models import Interaction, TapeNotFoundError
from rhinotape.sqlite_store import SQLiteCassetteStore

__all__ = [
    "DEFAULT_LATENCY_BUCKETS_MS",
    "MetricsRegistry",
    "export_cassette_metrics",
]

DEFAULT_LATENCY_BUCKETS_MS: tuple[float, ...] = (
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    2500.0,
    5000.0,
    10000.0,
)
_SQLITE_SUFFIXES = frozenset({".db", ".sqlite", ".sqlite3"})


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")


def _format_labels(pairs: tuple[tuple[str, str], ...]) -> str:
    inner = ",".join(f'{k}="{_escape_label(v)}"' for k, v in pairs)
    return f"{{{inner}}}"


class MetricsRegistry:
    """Thread-safe Prometheus/OpenMetrics collector for live sessions and stored cassettes."""

    def __init__(
        self,
        *,
        latency_buckets_ms: tuple[float, ...] = DEFAULT_LATENCY_BUCKETS_MS,
    ) -> None:
        self._buckets = tuple(sorted(set(float(b) for b in latency_buckets_ms if math.isfinite(b))))
        self._lock = threading.Lock()
        self._requests: dict[tuple[str, str, str, str], int] = defaultdict(int)
        self._tokens: dict[tuple[str, str, str], int] = defaultdict(int)
        self._cost: dict[tuple[str, str], float] = defaultdict(float)
        self._lat_buckets: dict[tuple[str, str], dict[float, int]] = {}
        self._lat_sum: dict[tuple[str, str], float] = defaultdict(float)
        self._lat_count: dict[tuple[str, str], int] = defaultdict(int)
        self._tools: dict[tuple[str, str, str], int] = defaultdict(int)

    def reset(self) -> None:
        """Clear all accumulated metrics."""
        with self._lock:
            self._requests.clear()
            self._tokens.clear()
            self._cost.clear()
            self._lat_buckets.clear()
            self._lat_sum.clear()
            self._lat_count.clear()
            self._tools.clear()

    def record_interaction(self, inter: Interaction, is_replay: bool = True) -> None:
        """Record a single recorded or replayed LLM interaction into this registry."""
        prov = inter.llm.provider or "unknown"
        model = inter.llm.model or "unknown"
        status = str(inter.response.status_code)
        source = "replay" if is_replay else "live"
        usage = inter.llm.usage
        raw_lat = inter.latency_ms
        lat = raw_lat if (math.isfinite(raw_lat) and raw_lat >= 0.0) else 0.0
        raw_cost = inter.llm.estimated_cost_usd
        cost = raw_cost if (math.isfinite(raw_cost) and raw_cost >= 0.0) else 0.0

        with self._lock:
            self._requests[(prov, model, status, source)] += 1
            self._tokens[(prov, model, "input")] += max(0, usage.input_tokens)
            self._tokens[(prov, model, "output")] += max(0, usage.output_tokens)
            self._tokens[(prov, model, "cached")] += max(0, usage.cached_input_tokens)
            self._tokens[(prov, model, "reasoning")] += max(0, usage.reasoning_tokens)
            self._cost[(prov, model)] += cost

            pm_key = (prov, model)
            if pm_key not in self._lat_buckets:
                self._lat_buckets[pm_key] = {b: 0 for b in self._buckets}
            bucket_map = self._lat_buckets[pm_key]
            for bound in self._buckets:
                if lat <= bound:
                    bucket_map[bound] += 1
            self._lat_sum[pm_key] += lat
            self._lat_count[pm_key] += 1

            for tc in inter.llm.tool_calls:
                self._tools[(prov, model, tc.name or "unknown")] += 1

    def record_cassette(self, cassette: Cassette, *, is_replay: bool = True) -> None:
        """Record every interaction in `cassette` into this registry."""
        for inter in cassette.interactions:
            self.record_interaction(inter, is_replay=is_replay)

    def make_session_hook(self) -> Callable[[Interaction, bool], None]:
        """Return an `on_interaction` callback compatible with `tape(..., on_interaction=...)`."""

        def _hook(inter: Interaction, was_recorded: bool) -> None:
            self.record_interaction(inter, is_replay=not was_recorded)

        return _hook

    def render_openmetrics(self) -> str:
        """Render recorded metrics in Prometheus / OpenMetrics text exposition format."""
        with self._lock:
            requests = dict(self._requests)
            tokens = dict(self._tokens)
            cost = dict(self._cost)
            lat_buckets = {k: dict(v) for k, v in self._lat_buckets.items()}
            lat_sum = dict(self._lat_sum)
            lat_count = dict(self._lat_count)
            tools = dict(self._tools)

        lines: list[str] = []

        if requests:
            lines.append("# HELP rhinotape_llm_requests_total Total LLM HTTP interactions.")
            lines.append("# TYPE rhinotape_llm_requests_total counter")
            for (prov, model, status, source), count in sorted(requests.items()):
                lbl = _format_labels(
                    (
                        ("provider", prov),
                        ("model", model),
                        ("status", status),
                        ("source", source),
                    )
                )
                lines.append(f"rhinotape_llm_requests_total{lbl} {count}")

        if tokens:
            lines.append("# HELP rhinotape_llm_tokens_total Total LLM tokens processed by type.")
            lines.append("# TYPE rhinotape_llm_tokens_total counter")
            for (prov, model, tok_type), count in sorted(tokens.items()):
                lbl = _format_labels((("provider", prov), ("model", model), ("type", tok_type)))
                lines.append(f"rhinotape_llm_tokens_total{lbl} {count}")

        if cost:
            lines.append("# HELP rhinotape_llm_cost_usd_total Estimated LLM API spend in USD.")
            lines.append("# TYPE rhinotape_llm_cost_usd_total counter")
            for (prov, model), total_usd in sorted(cost.items()):
                lbl = _format_labels((("provider", prov), ("model", model)))
                lines.append(f"rhinotape_llm_cost_usd_total{lbl} {total_usd:.8f}")

        if lat_count:
            lines.append("# HELP rhinotape_llm_latency_ms Recorded interaction latency in ms.")
            lines.append("# TYPE rhinotape_llm_latency_ms histogram")
            for prov, model in sorted(lat_count.keys()):
                bmap = lat_buckets[(prov, model)]
                for bound in self._buckets:
                    b_lbl = _format_labels(
                        (("provider", prov), ("model", model), ("le", f"{bound:g}"))
                    )
                    lines.append(f"rhinotape_llm_latency_ms_bucket{b_lbl} {bmap[bound]}")
                inf_lbl = _format_labels((("provider", prov), ("model", model), ("le", "+Inf")))
                lines.append(f"rhinotape_llm_latency_ms_bucket{inf_lbl} {lat_count[(prov, model)]}")
                pm_lbl = _format_labels((("provider", prov), ("model", model)))
                lines.append(f"rhinotape_llm_latency_ms_sum{pm_lbl} {lat_sum[(prov, model)]:.3f}")
                lines.append(f"rhinotape_llm_latency_ms_count{pm_lbl} {lat_count[(prov, model)]}")

        if tools:
            lines.append("# HELP rhinotape_tool_calls_total Total tool invocations by tool name.")
            lines.append("# TYPE rhinotape_tool_calls_total counter")
            for (prov, model, tool_name), count in sorted(tools.items()):
                lbl = _format_labels((("provider", prov), ("model", model), ("tool", tool_name)))
                lines.append(f"rhinotape_tool_calls_total{lbl} {count}")

        return ("\n".join(lines) + "\n") if lines else ""


def export_cassette_metrics(
    target: Cassette | str | Path,
    *,
    encryption_key: str | bytes | None = None,
) -> str:
    """Export Prometheus metrics for a cassette, directory, or SQLite cassette DB."""
    registry = MetricsRegistry()
    if isinstance(target, Cassette):
        registry.record_cassette(target, is_replay=True)
        return registry.render_openmetrics()

    target_path = Path(target)
    if not target_path.exists():
        raise TapeNotFoundError(f"Metrics target not found: {target_path}")

    if target_path.is_file() and target_path.suffix.lower() in _SQLITE_SUFFIXES:
        with SQLiteCassetteStore(target_path, encryption_key=encryption_key) as store:
            for key in store.list_keys():
                registry.record_cassette(store.load(key), is_replay=True)
    elif target_path.is_file():
        registry.record_cassette(
            Cassette.load(target_path, encryption_key=encryption_key),
            is_replay=True,
        )
    else:
        for fpath in iter_cassette_files(target_path):
            registry.record_cassette(
                Cassette.load(fpath, encryption_key=encryption_key),
                is_replay=True,
            )

    return registry.render_openmetrics()


def run_metrics_cli(
    target: Path,
    *,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape metrics` CLI subcommand."""
    rendered = export_cassette_metrics(target, encryption_key=encryption_key)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0
