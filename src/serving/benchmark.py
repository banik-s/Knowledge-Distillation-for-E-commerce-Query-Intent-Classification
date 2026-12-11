"""Benchmark FastAPI CPU student inference against live Gemini Flash API calls."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
import numpy as np
import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.teacher_labeler import call_gemini_teacher, create_genai_client

# Gemini 2.5 Flash standard reference pricing (USD per 1M tokens)
GEMINI_INPUT_PRICE_PER_1M = 0.30
GEMINI_OUTPUT_PRICE_PER_1M = 2.50


def load_queries(test_file: Path, num_queries: int) -> List[str]:
    queries: List[str] = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line)["query"])
    if not queries:
        raise ValueError(f"No queries found in {test_file}")
    # Cycle cleanly if num_queries > len(test_file)
    out = [queries[i % len(queries)] for i in range(num_queries)]
    return out


def wait_for_server(health_url: str, timeout_s: float = 45.0) -> Dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    last_err: Optional[Exception] = None
    while time.perf_counter() < deadline:
        try:
            resp = httpx.get(health_url, timeout=2.0)
            if resp.status_code == 200:
                return resp.json()
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"FastAPI server failed to become healthy at {health_url}: {last_err}")


def summarize_latencies(latencies_ms: List[float], wall_seconds: float) -> Dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "qps": round(len(latencies_ms) / max(wall_seconds, 1e-6), 2),
    }


def benchmark_fastapi(api_url: str, queries: List[str], warmup: int) -> Dict[str, Any]:
    latencies_ms: List[float] = []
    sample_response: Optional[Dict[str, Any]] = None

    with httpx.Client(timeout=30.0) as client:
        for i in range(warmup):
            q = queries[i % len(queries)]
            resp = client.post(api_url, json={"query": q})
            resp.raise_for_status()

        t_wall0 = time.perf_counter()
        for q in queries:
            t0 = time.perf_counter()
            resp = client.post(api_url, json={"query": q})
            resp.raise_for_status()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if sample_response is None:
                sample_response = {"request": {"query": q}, "response": resp.json()}
        wall_s = time.perf_counter() - t_wall0

    stats = summarize_latencies(latencies_ms, wall_s)
    return {
        "num_queries": len(queries),
        "warmup": warmup,
        **stats,
        "cost_per_1k_usd": 0.0,
        "cost_per_1m_usd": 0.0,
        "sample": sample_response,
    }


def benchmark_gemini_teacher(
    model_name: str, temperature: float, queries: List[str]
) -> Dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY / GOOGLE_API_KEY is required to benchmark Gemini Flash.")

    client = create_genai_client(api_key)
    latencies_ms: List[float] = []
    in_tokens: List[int] = []
    out_tokens: List[int] = []

    t_wall0 = time.perf_counter()
    for q in queries:
        _, _, lat_ms, in_tok, out_tok, _ = call_gemini_teacher(
            client=client,
            model_name=model_name,
            temperature=temperature,
            query=q,
        )
        latencies_ms.append(lat_ms)
        in_tokens.append(in_tok)
        out_tokens.append(out_tok)
    wall_s = time.perf_counter() - t_wall0

    avg_in = float(np.mean(in_tokens))
    avg_out = float(np.mean(out_tokens))
    cost_per_query = (avg_in / 1_000_000) * GEMINI_INPUT_PRICE_PER_1M + (
        avg_out / 1_000_000
    ) * GEMINI_OUTPUT_PRICE_PER_1M

    stats = summarize_latencies(latencies_ms, wall_s)
    return {
        "model_name": model_name,
        "num_queries": len(queries),
        **stats,
        "avg_input_tokens": round(avg_in, 2),
        "avg_output_tokens": round(avg_out, 2),
        "cost_per_1k_usd": round(cost_per_query * 1_000, 4),
        "cost_per_1m_usd": round(cost_per_query * 1_000_000, 2),
    }


def format_markdown_summary(results: Dict[str, Any]) -> str:
    ft = results["fastapi_cpu"]
    gm = results["gemini_flash"]
    speedup_p50 = gm["p50_ms"] / max(ft["p50_ms"], 1e-6)
    speedup_p95 = gm["p95_ms"] / max(ft["p95_ms"], 1e-6)
    quant_label = "INT8 Quantized" if results["health"].get("quantized") else "FP32"

    lines = [
        "# Latency & Cost Benchmark: FastAPI CPU vs. Gemini Flash",
        "",
        f"- **Student Endpoint:** `{results['api_url']}` (`{results['health'].get('model_dir')}`, CPU `{quant_label}`)",
        f"- **Teacher Model:** `{gm['model_name']}` (structured JSON, `thinking_budget=0`)",
        f"- **Sample Sizes:** FastAPI CPU = `{ft['num_queries']}` HTTP queries (`warmup={ft['warmup']}`); Gemini Flash = `{gm['num_queries']}` live sequential calls",
        "",
        "| Metric | Gemini Flash Teacher API | Distilled RoBERTa (FastAPI CPU) | Improvement |",
        "| :--- | :---: | :---: | :---: |",
        f"| **p50 Latency (ms)** | {gm['p50_ms']:.2f} | **{ft['p50_ms']:.2f}** | **{speedup_p50:.1f}x faster** |",
        f"| **p95 Latency (ms)** | {gm['p95_ms']:.2f} | **{ft['p95_ms']:.2f}** | **{speedup_p95:.1f}x faster** |",
        f"| **p99 Latency (ms)** | {gm['p99_ms']:.2f} | **{ft['p99_ms']:.2f}** | {gm['p99_ms'] / max(ft['p99_ms'], 1e-6):.1f}x faster |",
        f"| **Mean Latency (ms)** | {gm['mean_ms']:.2f} | **{ft['mean_ms']:.2f}** | {gm['mean_ms'] / max(ft['mean_ms'], 1e-6):.1f}x faster |",
        f"| **Sequential Throughput (QPS)** | {gm['qps']:.2f} | **{ft['qps']:.2f}** | **{ft['qps'] / max(gm['qps'], 1e-6):.1f}x higher** |",
        f"| **Avg Tokens / Query (In / Out)** | {gm['avg_input_tokens']:.1f} / {gm['avg_output_tokens']:.1f} | N/A (local) | — |",
        f"| **API Cost per 1K Queries** | ${gm['cost_per_1k_usd']:.4f} | **$0.00** | **100% API cost eliminated** |",
        f"| **API Cost per 1M Queries** | ${gm['cost_per_1m_usd']:.2f} | **$0.00** | **Saves ${gm['cost_per_1m_usd']:.2f} / 1M** |",
        "",
        "*Gemini 2.5 Flash cost calculated from measured average tokens at $0.30 / 1M input tokens and $2.50 / 1M output tokens.*",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FastAPI CPU vs Gemini Flash.")
    parser.add_argument("--api_url", type=str, default="http://localhost:8000/predict")
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--num_queries", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--gemini_num_queries", type=int, default=12)
    parser.add_argument("--spawn_server", action="store_true")
    parser.add_argument("--quantize_int8", action="store_true")
    parser.add_argument("--reports_dir", type=str, default=None)
    args = parser.parse_args()

    load_dotenv()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    test_file = Path(args.test_file or Path(cfg["paths"]["processed_dir"]) / "test.jsonl")
    reports_dir = Path(args.reports_dir or cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    student_queries = load_queries(test_file, args.num_queries)
    gemini_queries = load_queries(test_file, args.gemini_num_queries)

    parsed_url = urlparse(args.api_url)
    host = parsed_url.hostname or "127.0.0.1"
    port = parsed_url.port or 8000
    health_url = f"{parsed_url.scheme}://{host}:{port}/health"

    server_proc: Optional[subprocess.Popen] = None
    try:
        if args.spawn_server:
            env = os.environ.copy()
            env["QUANTIZE_INT8"] = "true" if args.quantize_int8 else "false"
            server_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "src.serving.app:app",
                    "--host",
                    host,
                    "--port",
                    str(port),
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        health_info = wait_for_server(health_url)
        print(f"FastAPI healthy: {health_info}", flush=True)

        fastapi_stats = benchmark_fastapi(args.api_url, student_queries, warmup=args.warmup)
        print(
            f"FastAPI CPU ({fastapi_stats['num_queries']} queries): "
            f"p50={fastapi_stats['p50_ms']}ms, p95={fastapi_stats['p95_ms']}ms, "
            f"p99={fastapi_stats['p99_ms']}ms, QPS={fastapi_stats['qps']}",
            flush=True,
        )

        gemini_stats = benchmark_gemini_teacher(
            model_name=cfg["teacher"]["model_name"],
            temperature=float(cfg["teacher"].get("temperature", 0.0)),
            queries=gemini_queries,
        )
        print(
            f"Gemini Flash ({gemini_stats['num_queries']} queries): "
            f"p50={gemini_stats['p50_ms']}ms, p95={gemini_stats['p95_ms']}ms, "
            f"QPS={gemini_stats['qps']}, cost/1M=${gemini_stats['cost_per_1m_usd']}",
            flush=True,
        )
    finally:
        if server_proc is not None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()

    results = {
        "api_url": args.api_url,
        "health": health_info,
        "fastapi_cpu": fastapi_stats,
        "gemini_flash": gemini_stats,
    }

    with open(reports_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    summary_md = format_markdown_summary(results)
    summary_path = reports_dir / "benchmark_summary.md"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary_md)

    print(f"Saved benchmark results to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
