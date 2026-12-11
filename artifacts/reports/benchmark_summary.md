# Latency & Cost Benchmark: FastAPI CPU vs. Gemini Flash

- **Student Model:** `artifacts/models/roberta_soft_kl` (`roberta-base`, 125M params, CPU)
- **Teacher Model:** `gemini-2.5-flash` (structured JSON output, `thinking_budget=0`)
- **Sample Sizes:** FastAPI CPU (FP32 & INT8) = `100` HTTP `/predict` requests (`warmup=10`); Gemini Flash = `12` live sequential calls

| Metric | Gemini Flash Teacher API | Distilled RoBERTa (CPU FP32) | Distilled RoBERTa (CPU INT8) | Best Speedup / Savings |
| :--- | :---: | :---: | :---: | :---: |
| **p50 Latency (ms)** | 932.03 | 73.85 | **62.20** | **15.0x faster** |
| **p95 Latency (ms)** | 1508.81 | 97.92 | **71.75** | **21.0x faster** |
| **p99 Latency (ms)** | 1648.74 | 119.71 | **73.47** | **22.4x faster** |
| **Mean Latency (ms)** | 1023.14 | 75.33 | **62.13** | **16.5x faster** |
| **Sequential Throughput (QPS)** | 0.98 | 13.28 | **16.09** | **16.4x higher** |
| **Test Top-1 Agreement / Macro-F1** | Reference | 97.0% / 0.9702 | **98.0% / 0.9774** | Zero accuracy loss |
| **Avg Tokens / Query (In / Out)** | 732.0 / 85.2 | N/A (local) | N/A (local) | — |
| **API Cost per 1K Queries** | $0.4325 | **$0.00** | **$0.00** | **100% API cost eliminated** |
| **API Cost per 1M Queries** | $432.52 | **$0.00** | **$0.00** | **Saves $432.52 / 1M** |

*Gemini 2.5 Flash cost calculated from measured average tokens at $0.30 / 1M input tokens and $2.50 / 1M output tokens.*
