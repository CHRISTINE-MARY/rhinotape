"""Async concurrency, throughput, and tail-latency replay benchmark harness."""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from rhinotape.cassette import Cassette
from rhinotape.models import Interaction, TapeMode, TapeNotFoundError
from rhinotape.session import TapeSession
from rhinotape.slo import percentile
from rhinotape.transport import AsyncTapeTransport

__all__ = [
    "LoadBenchmarkResult",
    "render_benchmark_markdown",
    "render_benchmark_text",
    "run_replay_benchmark",
]


@dataclass(frozen=True)
class LoadBenchmarkResult:
    """Throughput and client-side percentile latency results from concurrent replay."""

    target: str
    total_requests: int
    concurrency: int
    succeeded: int
    failed: int
    elapsed_ms: float
    requests_per_second: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    max_latency_ms: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "total_requests": self.total_requests,
            "concurrency": self.concurrency,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "requests_per_second": round(self.requests_per_second, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "max_latency_ms": round(self.max_latency_ms, 2),
            "passed": self.passed,
        }


async def _drive_concurrent_replay(
    tape_path: Path,
    interactions: list[Interaction],
    *,
    total_requests: int,
    concurrency: int,
    replay_latency_scale: float,
    encryption_key: str | None,
) -> tuple[int, int, list[float], float]:
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    succeeded = 0
    failed = 0

    async with TapeSession(
        tape_path,
        mode=TapeMode.REPLAY,
        allow_playback_repeats=True,
        replay_latency_scale=replay_latency_scale,
        match_on=("method", "path"),
        patch_httpx=False,
        encryption_key=encryption_key,
    ) as session:
        transport = AsyncTapeTransport(session)
        async with httpx.AsyncClient(transport=transport) as client:

            async def _one(seq_idx: int) -> None:
                nonlocal succeeded, failed
                inter = interactions[seq_idx % len(interactions)]
                req = inter.request
                async with sem:
                    t0 = time.perf_counter()
                    try:
                        if isinstance(req.body, (dict, list)):
                            resp = await client.request(
                                req.method,
                                req.url,
                                headers=req.headers,
                                json=req.body,
                            )
                        elif isinstance(req.body, str):
                            resp = await client.request(
                                req.method,
                                req.url,
                                headers=req.headers,
                                content=req.body.encode("utf-8"),
                            )
                        else:
                            resp = await client.request(req.method, req.url, headers=req.headers)
                        _ = resp.status_code
                        succeeded += 1
                    except Exception:
                        failed += 1
                    finally:
                        latencies.append((time.perf_counter() - t0) * 1000.0)

            wall_start = time.perf_counter()
            await asyncio.gather(*(_one(i) for i in range(total_requests)))
            elapsed_ms = (time.perf_counter() - wall_start) * 1000.0

    return (succeeded, failed, latencies, elapsed_ms)


def run_replay_benchmark(
    cassette_or_path: Cassette | Path | str,
    *,
    total_requests: int = 50,
    concurrency: int = 10,
    max_p95_ms: float | None = None,
    replay_latency_scale: float = 0.0,
    encryption_key: str | None = None,
) -> LoadBenchmarkResult:
    """Benchmark concurrent `AsyncTapeTransport` replay throughput and tail latency."""
    tr_obj: object = total_requests
    if isinstance(tr_obj, bool) or total_requests < 1:
        raise ValueError("total_requests must be >= 1.")
    cc_obj: object = concurrency
    if isinstance(cc_obj, bool) or concurrency < 1:
        raise ValueError("concurrency must be >= 1.")
    if max_p95_ms is not None:
        mp_obj: object = max_p95_ms
        if isinstance(mp_obj, bool) or not math.isfinite(max_p95_ms) or max_p95_ms < 0.0:
            raise ValueError("max_p95_ms must be finite and >= 0.")

    if isinstance(cassette_or_path, Cassette):
        cas = cassette_or_path
        label = str(cas.path)
    else:
        src_path = Path(cassette_or_path)
        if not src_path.exists():
            raise TapeNotFoundError(f"Cassette not found: {src_path}")
        cas = Cassette.load(src_path, encryption_key=encryption_key)
        label = str(src_path)

    if not cas.interactions:
        raise ValueError("Cannot benchmark an empty cassette with 0 recorded interactions.")

    path_exists = Path(cas.path).is_file() if not isinstance(cassette_or_path, Cassette) else False
    if path_exists:
        succeeded, failed, latencies, elapsed_ms = asyncio.run(
            _drive_concurrent_replay(
                Path(cas.path),
                list(cas.interactions),
                total_requests=total_requests,
                concurrency=concurrency,
                replay_latency_scale=replay_latency_scale,
                encryption_key=encryption_key,
            )
        )
    else:
        with tempfile.TemporaryDirectory(prefix="rhinotape_bench_") as tmp_dir:
            temp_tape = Path(tmp_dir) / "bench.tape.json"
            cas.clone(temp_tape).save(encryption_key=encryption_key)
            succeeded, failed, latencies, elapsed_ms = asyncio.run(
                _drive_concurrent_replay(
                    temp_tape,
                    list(cas.interactions),
                    total_requests=total_requests,
                    concurrency=concurrency,
                    replay_latency_scale=replay_latency_scale,
                    encryption_key=encryption_key,
                )
            )

    safe_elapsed = max(elapsed_ms, 0.001)
    rps = round((succeeded / safe_elapsed) * 1000.0, 2)
    p50 = round(percentile(latencies, 50.0), 2) if latencies else 0.0
    p95 = round(percentile(latencies, 95.0), 2) if latencies else 0.0
    p99 = round(percentile(latencies, 99.0), 2) if latencies else 0.0
    max_lat = round(max(latencies), 2) if latencies else 0.0
    passed = failed == 0 and (max_p95_ms is None or p95 <= max_p95_ms)

    return LoadBenchmarkResult(
        target=label,
        total_requests=total_requests,
        concurrency=concurrency,
        succeeded=succeeded,
        failed=failed,
        elapsed_ms=round(elapsed_ms, 2),
        requests_per_second=rps,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
        max_latency_ms=max_lat,
        passed=passed,
    )


def render_benchmark_text(result: LoadBenchmarkResult) -> str:
    """Render concise plain-text concurrent replay benchmark report."""
    status = "PASS" if result.passed else "FAIL"
    return (
        f"Async Replay Benchmark [{status}]: {result.target}\n"
        f"Requests: {result.succeeded}/{result.total_requests} succeeded "
        f"(failed={result.failed}, concurrency={result.concurrency})\n"
        f"Elapsed: {result.elapsed_ms:.2f}ms | Throughput: {result.requests_per_second:.1f} req/s\n"
        f"Latency (ms): p50={result.p50_latency_ms:.2f}, p95={result.p95_latency_ms:.2f}, "
        f"p99={result.p99_latency_ms:.2f}, max={result.max_latency_ms:.2f}\n"
    )


def render_benchmark_markdown(result: LoadBenchmarkResult) -> str:
    """Render GFM Markdown concurrent replay benchmark report."""
    status = "PASS" if result.passed else "FAIL"
    return (
        f"## Async Replay Benchmark (`{result.target}`) — {status}\n\n"
        "| Metric | Value |\n"
        "| --- | ---: |\n"
        f"| Total Requests | {result.total_requests} |\n"
        f"| Concurrency | {result.concurrency} |\n"
        f"| Succeeded / Failed | {result.succeeded} / {result.failed} |\n"
        f"| Elapsed Time | {result.elapsed_ms:.2f} ms |\n"
        f"| Throughput | {result.requests_per_second:.1f} req/s |\n"
        f"| P50 Latency | {result.p50_latency_ms:.2f} ms |\n"
        f"| P95 Latency | {result.p95_latency_ms:.2f} ms |\n"
        f"| P99 Latency | {result.p99_latency_ms:.2f} ms |\n"
        f"| Max Latency | {result.max_latency_ms:.2f} ms |\n"
    )


def run_bench_cli(
    target: Path,
    *,
    total_requests: int = 50,
    concurrency: int = 10,
    max_p95_ms: float | None = None,
    as_markdown: bool = False,
    as_json: bool = False,
    output: Path | None = None,
    encryption_key: str | None = None,
) -> int:
    """Execute `rhinotape bench` CLI subcommand."""
    result = run_replay_benchmark(
        target,
        total_requests=total_requests,
        concurrency=concurrency,
        max_p95_ms=max_p95_ms,
        encryption_key=encryption_key,
    )
    if as_json:
        rendered = json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n"
    elif as_markdown:
        rendered = render_benchmark_markdown(result)
    else:
        rendered = render_benchmark_text(result)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")

    return 0 if result.passed else 1
