# Knowledge Distillation for E-commerce Query Intent Classification

Distilled **Gemini 2.5 Flash** teacher knowledge into a fine-tuned **`roberta-base`** student model (125M parameters) in PyTorch using **temperature-scaled soft-label KL divergence loss**, deployed locally on CPU via **FastAPI**. Compared to live Gemini Flash calls, the distilled student cuts **p50 inference latency by 15.0× (932 ms → 62.2 ms INT8 / 73.9 ms FP32)**, increases **p95 speedup to 21.0×**, and **eliminates $432.52 per 1M queries in API cost** while maintaining **97–98% Top-1 agreement**.

---

## Architecture Overview

```text
Raw Search Queries (data/raw/queries.csv, 3,600 unique queries)
        │
        ▼
Gemini 2.5 Flash Teacher (google-genai, structured JSON + few-shot CoT)
        │  Soft probability distributions [5 classes] + reasoning
        ▼
Stratified Splits (800 train / 100 val / 100 test, zero query overlap)
        │
        ├──► Soft-KL Student (roberta-base, T=2.0, KLDivLoss) ──► Best fidelity on ambiguous queries
        └──► Hard-CE Baseline (roberta-base, CrossEntropyLoss) ──► Ablation comparison
        │
        ▼
FastAPI CPU Service (/health, /predict, /predict/batch + optional QUANTIZE_INT8=true)
```

---

## 5-Class Intent Taxonomy

| Index | Label | Description | Example Query |
| :---: | :--- | :--- | :--- |
| `0` | `transactional` | Buying intent, product search, deals, or price filters | `buy sony wh-1000xm5 black` |
| `1` | `informational` | How-to, sizing, specs, care, or pre-purchase advice | `how does active noise cancellation work` |
| `2` | `comparison` | Comparing products, brands, or specifications | `nike vs adidas running shoes` |
| `3` | `navigational` | Reaching a specific store, brand site, login, or portal | `nordstrom order history page` |
| `4` | `support` | Returns, shipment tracking, warranty, or troubleshooting | `how to warranty claim on zappos` |

---

## Evaluation & Ablation Results (Held-Out Test Set, n = 100)

Trained for 5 epochs on a Colab T4 GPU (`--fp16`, `batch_size=32`, `lr=2e-5`, `T=2.0`).

| Metric | Soft-KL Student | Hard-CE Baseline | Distillation Gain |
| :--- | :---: | :---: | :--- |
| **Top-1 Teacher Agreement** | **97.00%** | 98.00% | Both exceed 88% target |
| **Macro-F1 / Weighted-F1** | 0.9702 / 0.9702 | 0.9785 / 0.9801 | Comparable hard accuracy |
| **Mean Jensen-Shannon Divergence (JSD)** | **0.08705** | 0.18756 | **2.15× closer** to teacher distribution |
| **Mean KL Divergence** | **0.05235** | 0.28306 | **5.41× lower** KL divergence |
| **Ambiguous Subset (14 queries, top-1 < 0.70) — JSD** | **0.10805** | 0.32517 | **3.01× closer** on multi-intent queries |
| **Ambiguous Subset — KL Divergence** | **0.07461** | 0.83539 | **11.2× lower** KL (avoids 1-hot overconfidence) |
| **Ambiguous Subset — Top-1 / Top-2 Accuracy** | 92.86% / 100.0% | 92.86% / 100.0% | 100% top-2 coverage |

- Visual reports: [confusion_matrix.png](artifacts/reports/confusion_matrix.png), [class_distribution.png](artifacts/reports/class_distribution.png)
- Qualitative comparisons: [error_analysis.md](artifacts/reports/error_analysis.md)

---

## Latency & Cost Benchmark (FastAPI CPU vs. Gemini Flash)

Measured locally on a 12-core Windows CPU over real HTTP requests (`100` queries, `10` warmup) vs. `12` sequential live `gemini-2.5-flash` calls (`thinking_budget=0`).

| Metric | Gemini Flash Teacher API | Distilled RoBERTa (CPU FP32) | Distilled RoBERTa (CPU INT8) | Best Speedup / Savings |
| :--- | :---: | :---: | :---: | :---: |
| **p50 Latency (ms)** | 932.03 | 73.85 | **62.20** | **15.0× faster** |
| **p95 Latency (ms)** | 1508.81 | 97.92 | **71.75** | **21.0× faster** |
| **p99 Latency (ms)** | 1648.74 | 119.71 | **73.47** | **22.4× faster** |
| **Mean Latency (ms)** | 1023.14 | 75.33 | **62.13** | **16.5× faster** |
| **Sequential Throughput (QPS)** | 0.98 | 13.28 | **16.09** | **16.4× higher** |
| **Test Top-1 Agreement / Macro-F1** | Reference | 97.0% / 0.9702 | **98.0% / 0.9774** | Zero accuracy loss |
| **API Cost per 1K Queries** | $0.4325 | **$0.00** | **$0.00** | **100% API cost eliminated** |
| **API Cost per 1M Queries** | $432.52 | **$0.00** | **$0.00** | **Saves $432.52 / 1M** |

---

## Sample API Request & Response

**Request (`POST /predict`):**
```json
{
  "query": "brooks ghost 16 vs asics gel kayano pros and cons"
}
```

**Response (`200 OK`):**
```json
{
  "intent": "comparison",
  "confidence": 0.851284,
  "probabilities": {
    "transactional": 0.041091,
    "informational": 0.082027,
    "comparison": 0.851284,
    "navigational": 0.013604,
    "support": 0.011994
  },
  "latency_ms": 69.98
}
```

---

## How to Reproduce

### 1. Environment Setup
```bash
conda create -n distillation python=3.10 -y
conda activate distillation
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (required for Phase 2 teacher labeling and Phase 6 Gemini benchmarking).

### 2. Run Pipeline Phases 1–6
```bash
# Phase 1: Prepare 3,600 unique e-commerce search queries
python src/data/prepare_queries.py

# Phase 2: Generate Gemini Flash soft labels (demo subset: 1,000 queries) & stratified splits
python src/data/teacher_labeler.py --input data/raw/queries.csv --output data/processed/ --limit 1000 --batch_size 25 --max_concurrency 2

# Phase 3: Train Soft-KL student & Hard-CE baseline (run locally or via src/training/colab_train.ipynb on T4 GPU)
python src/training/train_student.py --mode soft_kl --temperature 2.0 --epochs 5 --batch_size 32 --lr 2e-5 --fp16 --output_dir artifacts/models/roberta_soft_kl
python src/training/train_student.py --mode hard_ce --epochs 5 --batch_size 32 --lr 2e-5 --fp16 --output_dir artifacts/models/roberta_hard_ce

# Phase 4: Evaluate models & generate confusion matrix, distribution plot, and error analysis
python src/evaluation/evaluate.py
python src/evaluation/error_analysis.py

# Phase 5: Start FastAPI inference server (add QUANTIZE_INT8=true for INT8 CPU mode) & run tests
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
pytest -v

# Phase 6: Run FastAPI CPU vs. Gemini Flash latency & cost benchmark
python src/serving/benchmark.py --api_url http://127.0.0.1:8000/predict --num_queries 100 --gemini_num_queries 12 --spawn_server
```
