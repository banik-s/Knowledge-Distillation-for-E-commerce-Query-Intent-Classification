# Project Plan: Knowledge Distillation for E-commerce Query Intent Classification

## 1. Objective & Problem Statement
Build an end-to-end knowledge distillation pipeline and real-time inference service matching the following specification:

> **Knowledge Distillation for E-commerce Query Intent Classification** | KL Divergence, RoBERTa, PyTorch, FastAPI  
> Distilled Gemini Flash teacher knowledge into a fine-tuned RoBERTa-base student model for real-time e-commerce query intent classification using soft-label KL divergence loss; deployed via FastAPI, cutting inference latency and eliminating per-query API cost.

### Architectural Approach
- **Teacher Model:** Gemini Flash (`gemini-2.5-flash` via `google-genai` SDK) using few-shot prompting and structured JSON outputs to generate soft probability distributions across 5 e-commerce intent classes.
- **Student Model:** `roberta-base` (125M parameters, Hugging Face `AutoModelForSequenceClassification`) trained in **PyTorch** using **soft-label KL Divergence loss** with temperature scaling.
- **Ablation Baseline:** Train a second `roberta-base` model using standard hard-label Cross-Entropy loss on the same teacher-labeled dataset to prove the advantage of soft-label distillation on ambiguous queries.
- **Serving & Benchmarking:** Deploy the distilled student locally on CPU via **FastAPI** and benchmark p50/p95 latency, throughput, and cost per 1M queries against live Gemini Flash API calls.
- **Compute Split:** Data prep, teacher labeling, FastAPI serving, and benchmarking run locally on CPU. Student training runs on **Google Colab Pro (T4/L4 GPU)** via a self-contained training script/notebook.

---

## 2. E-commerce Intent Taxonomy (5 Classes)
Every search query is mapped to a 5-class probability distribution summing to `1.0` (fixed label index order):

| Index | Label | Description | Examples |
| :---: | :--- | :--- | :--- |
| `0` | `transactional` | User intends to buy, browse products to purchase, or check deals/prices | *"buy sony wh-1000xm5"*, *"running shoes under 3000"*, *"coffee maker"* |
| `1` | `informational` | User wants to learn how a product works, sizing, specs, or general advice before buying | *"how does active noise cancellation work"*, *"what size tv for 10ft living room"* |
| `2` | `comparison` | User is explicitly comparing products, brands, or specifications | *"nike vs adidas running shoes"*, *"oled vs qled tv"*, *"iphone 16 vs pixel 9 camera"* |
| `3` | `navigational` | User is trying to reach a specific brand page, store, account page, or portal | *"amazon login"*, *"nike official store"*, *"myntra gift card balance"* |
| `4` | `support` | User needs post-purchase help, returns, tracking, warranty, or troubleshooting | *"return damaged order"*, *"track my shipment"*, *"cancel prime membership"* |

---

## 3. Target Repository Structure

```text
ecommerce-intent-distillation/
├── planning.md
├── README.md
├── requirements.txt
├── .env.example                  # GEMINI_API_KEY=...
├── .gitignore
├── configs/
│   └── config.yaml               # Labels, hyperparameters, paths, temperature T
├── data/
│   ├── raw/                      # Raw e-commerce queries (queries.csv)
│   ├── processed/                # Teacher soft-labeled train/val/test JSONL files
│   └── splits/                   # Clean train/val/test split indices
├── src/
│   ├── data/
│   │   ├── prepare_queries.py    # Load/collect, deduplicate, clean 3,500–5,000 queries
│   │   └── teacher_labeler.py    # Async Gemini Flash structured JSON soft-labeler + caching
│   ├── training/
│   │   ├── dataset.py            # PyTorch Dataset returning input_ids, attention_mask, soft_labels, hard_label
│   │   ├── losses.py             # Soft-label KL Divergence loss with temperature scaling
│   │   ├── train_student.py      # PyTorch training loop (supports --mode soft_kl | hard_ce)
│   │   └── colab_train.ipynb     # Thin Colab Pro wrapper calling train_student.py on T4/L4
│   ├── evaluation/
│   │   ├── evaluate.py           # Top-1 agreement, Macro-F1, Jensen-Shannon Divergence, class dist
│   │   └── error_analysis.py     # Exports ambiguous & disagreed query examples
│   └── serving/
│       ├── app.py                # FastAPI app (/health, /predict, /predict/batch)
│       ├── schemas.py            # Pydantic request/response models
│       ├── predictor.py          # Model loader + CPU inference (+ optional INT8 quantization)
│       └── benchmark.py          # Latency (p50/p95) & cost comparison: FastAPI CPU vs Gemini Flash
├── artifacts/
│   ├── models/                   # Saved distilled RoBERTa weights & tokenizer (gitignored)
│   └── reports/                  # Evaluation JSON, plots, benchmark markdown tables
└── tests/
    ├── test_losses.py            # Unit tests for KL divergence & probability normalization
    └── test_api.py               # FastAPI TestClient tests
```

---

## 4. Tech Stack, Config & Data Schemas

### `requirements.txt`
```text
google-genai
torch
transformers
datasets
accelerate
scikit-learn
scipy
numpy
pandas
matplotlib
seaborn
fastapi
uvicorn[standard]
pydantic
httpx
pyyaml
python-dotenv
tqdm
pytest
```

### `configs/config.yaml`
```yaml
seed: 42
labels:
  - transactional
  - informational
  - comparison
  - navigational
  - support

teacher:
  model_name: "gemini-2.5-flash"
  temperature: 0.0
  max_concurrency: 10

student:
  model_name: "roberta-base"
  max_length: 64
  temperature: 2.0
  alpha: 1.0          # 1.0 = pure soft-label KL divergence
  epochs: 5
  batch_size: 32
  learning_rate: 2e-5
  weight_decay: 0.01
  warmup_ratio: 0.1

paths:
  raw_queries: "data/raw/queries.csv"
  processed_dir: "data/processed"
  model_dir: "artifacts/models"
  reports_dir: "artifacts/reports"
```

### Processed JSONL Record Schema (`data/processed/{train,val,test}.jsonl`)
```json
{
  "query_id": "q_0001",
  "query": "nike vs adidas running shoes",
  "probabilities": [0.15, 0.05, 0.78, 0.01, 0.01],
  "hard_label": 2,
  "hard_label_name": "comparison",
  "entropy": 0.674,
  "reasoning": "The user is explicitly comparing two brands of running shoes.",
  "teacher_latency_ms": 412.5
}
```

---

## 5. Phase-by-Phase Execution Plan

### Phase 1: Project Setup & Dataset Preparation
**Goal:** Assemble a clean, realistic dataset of **3,500–5,000 unique e-commerce search queries** covering all 5 intent classes.

1. Initialize the folder structure, `configs/config.yaml`, `requirements.txt`, `.env.example`, and `.gitignore` (ignore `.env`, `artifacts/models/`, `__pycache__/`, `.pytest_cache/`).
2. Implement `src/data/prepare_queries.py`:
   - Source realistic e-commerce queries (e.g., sample from Hugging Face `tasksource/esci` or Amazon Shopping Queries for transactional/comparison queries, supplemented with curated/generated informational, navigational, and support e-commerce queries so all 5 classes have balanced representation).
   - Clean whitespace, lowercase-normalize for deduplication, drop queries shorter than 2 characters or longer than 200 characters.
   - Save a clean master list of 3,500–5,000 unique queries to `data/raw/queries.csv` with columns `query_id,query`.

### Phase 2: Teacher Soft-Label Generation (Gemini Flash)
**Goal:** Generate calibrated soft probability distributions from Gemini Flash with full reproducibility, checkpointing, and latency/cost logging.

1. Implement `src/data/teacher_labeler.py` using `google-genai` (`gemini-2.5-flash`):
   - Define a Pydantic response schema enforcing:
     - `reasoning`: brief 1-sentence rationale (improves label quality via short CoT).
     - `probabilities`: object with float fields `transactional`, `informational`, `comparison`, `navigational`, `support`.
   - Use a **Few-Shot System Prompt** containing 5 clear examples (1 per intent, including at least 2 ambiguous queries showing split probabilities like `0.65 / 0.25 / 0.10`).
   - Post-process every response: clamp negative values to `0.0`, normalize probabilities so `sum == 1.0`, derive `hard_label = argmax(probabilities)`, and compute Shannon entropy.
   - Implement **resume-safe JSONL checkpointing** (append each labeled row immediately so interrupted runs resume cleanly) and rate-limited async/threaded concurrency with exponential backoff.
   - Log per-query API latency (ms) and token usage (input/output tokens) to `artifacts/reports/teacher_stats.json`.
2. Perform a **stratified split** on `hard_label`:
   - **Train:** 80% (~2,800–4,000 queries)
   - **Validation:** 10% (~350–500 queries)
   - **Test:** 10% (~350–500 queries)
   - Verify zero query overlap across splits and save to `data/processed/{train,val,test}.jsonl`.

### Phase 3: Student Model & PyTorch KL Divergence Training
**Goal:** Fine-tune `roberta-base` in PyTorch using soft-label KL divergence loss, plus a hard-label CE baseline for ablation.

1. Implement `src/training/dataset.py`:
   - Tokenize queries with `RobertaTokenizerFast.from_pretrained("roberta-base")` using `max_length=64`, `padding="max_length"`, `truncation=True`.
   - Return `input_ids`, `attention_mask`, `soft_labels` (`torch.float32`, shape `[5]`), and `hard_label` (`torch.long`).
2. Implement `src/training/losses.py`:
   - **Soft-Label KL Divergence (`SoftKLDivLoss`):**
     - Given student raw logits $z \in \mathbb{R}^{B \times 5}$, teacher probabilities $p \in \mathbb{R}^{B \times 5}$, and temperature $T$ (default `T = 2.0`):
     - Convert teacher probabilities to temperature-scaled distribution without double-softmaxing:
       $$p_T = \text{softmax}\left(\frac{\log(\text{clamp}(p, 10^{-7}))}{T}\right)$$
     - Compute student log-probabilities:
       $$\log q_T = \text{log\_softmax}\left(\frac{z}{T}\right)$$
     - Compute loss:
       $$\mathcal{L}_{\text{KD}} = T^2 \cdot \text{KLDivLoss}(\log q_T, p_T, \text{reduction}=\text{"batchmean"})$$
     - Support an optional hybrid mode $\alpha \cdot \mathcal{L}_{\text{KD}} + (1 - \alpha) \cdot \mathcal{L}_{\text{CE}}$ (default `alpha = 1.0` for pure soft-label KL divergence).
3. Implement `src/training/train_student.py`:
   - CLI flags: `--mode [soft_kl|hard_ce]`, `--temperature 2.0`, `--epochs 5`, `--batch_size 32`, `--lr 2e-5`, `--fp16`, `--output_dir`.
   - Auto-detect device (`cuda` -> `mps` -> `cpu`).
   - Use `AdamW`, linear warmup (10% of steps) + cosine decay scheduler, gradient clipping (`max_norm=1.0`), and `torch.amp.autocast` when on CUDA.
   - Track validation KL divergence, Top-1 teacher agreement, and Macro-F1 after each epoch; save the best checkpoint with `model.save_pretrained()` and `tokenizer.save_pretrained()`.
4. Create `src/training/colab_train.ipynb`:
   - Minimal notebook for Google Colab Pro (T4/L4): mounts Drive or clones repo, installs requirements, runs `train_student.py --mode soft_kl --fp16` and `train_student.py --mode hard_ce --fp16`, and zips/exports the best checkpoints to `artifacts/models/roberta_soft_kl/` and `artifacts/models/roberta_hard_ce/`.

### Phase 4: Evaluation & Ablation Analysis
**Goal:** Quantitatively prove student fidelity to Gemini Flash and compare soft-KL vs. hard-CE.

1. Implement `src/evaluation/evaluate.py` on the held-out `data/processed/test.jsonl`:
   - **Top-1 Teacher-Student Agreement (%)**
   - **Macro-F1 & Weighted-F1** (treating Gemini Flash argmax as reference)
   - **Mean Jensen-Shannon Divergence (JSD)** using `scipy.spatial.distance.jensenshannon` (lower is closer to teacher distribution)
   - **Mean KL Divergence** on the test set
   - **Ambiguous-Query Subset Analysis:** Filter test queries where teacher top-1 probability `< 0.70` and compare Soft-KL vs. Hard-CE JSD and Top-2 accuracy.
   - Save metrics to `artifacts/reports/eval_metrics.json` and generate two plots in `artifacts/reports/`:
     - `confusion_matrix.png` (Teacher vs. Soft-KL Student)
     - `class_distribution.png` (Teacher vs. Soft-KL Student vs. Hard-CE Student)
2. Implement `src/evaluation/error_analysis.py` to export 10–15 sample predictions (including disagreements and ambiguous queries) comparing teacher vs. student probability vectors to `artifacts/reports/error_analysis.md`.

### Phase 5: FastAPI Real-Time Inference Service (CPU)
**Goal:** Serve the distilled `roberta-base` model locally on CPU with low latency and clean API contracts.

1. Implement `src/serving/predictor.py`:
   - Load tokenizer and `roberta-base` weights once at startup in `eval()` mode with `torch.inference_mode()`.
   - Add an optional `QUANTIZE_INT8=true` env flag to apply PyTorch dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic` on `nn.Linear`) and measure its latency/accuracy trade-off.
2. Implement `src/serving/app.py` and `src/serving/schemas.py`:
   - Use FastAPI `lifespan` context manager to load the model once and run a warmup forward pass.
   - Endpoints:
     - `GET /health` -> returns `status`, `model_dir`, `device` (`cpu`), `quantized`.
     - `POST /predict` -> accepts `{"query": "..."}`, returns `intent`, `confidence`, `probabilities` (dict of all 5 classes), and `latency_ms`.
     - `POST /predict/batch` -> accepts `{"queries": [...]}` (max 64), returns `predictions` list and `total_latency_ms`.
3. Write `tests/test_losses.py` and `tests/test_api.py` and ensure `pytest` passes.

### Phase 6: End-to-End Latency & Cost Benchmarking
**Goal:** Produce real, defensible numbers for the README and resume bullet.

1. Implement `src/serving/benchmark.py`:
   - Sample 100 queries from `data/processed/test.jsonl`.
   - Measure **FastAPI Local CPU** (`/predict` over HTTP via `httpx`): warmup 10 calls, then record p50, p95, p99 latency (ms), throughput (QPS), and per-query API cost (`$0.00`).
   - Measure **Gemini Flash Teacher API** on the same 100 queries: record p50, p95, p99 latency (ms), average input/output tokens, and calculated cost per 1,000 and per 1,000,000 queries based on current Gemini Flash pricing.
   - Output a clean comparison table to `artifacts/reports/benchmark_summary.md`.

---

## 6. Key Commands Reference

```bash
# Phase 1: Prepare raw queries
python src/data/prepare_queries.py

# Phase 2: Generate Gemini Flash soft labels & stratified splits
python src/data/teacher_labeler.py --input data/raw/queries.csv --output data/processed/

# Phase 3: Train student models (run on Google Colab Pro T4/L4)
python src/training/train_student.py --mode soft_kl --temperature 2.0 --epochs 5 --batch_size 32 --lr 2e-5 --fp16 --output_dir artifacts/models/roberta_soft_kl
python src/training/train_student.py --mode hard_ce --epochs 5 --batch_size 32 --lr 2e-5 --fp16 --output_dir artifacts/models/roberta_hard_ce

# Phase 4: Evaluate & run error analysis
python src/evaluation/evaluate.py
python src/evaluation/error_analysis.py

# Phase 5: Run FastAPI locally on CPU & execute tests
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
pytest -v

# Phase 6: Run latency & cost benchmark
python src/serving/benchmark.py --api_url http://localhost:8000/predict --num_queries 100
```

---

## 7. Verification & Acceptance Criteria
Before considering the project complete, verify all items below:
- [ ] `pytest` passes for KL divergence loss math, probability normalization, and FastAPI endpoints.
- [ ] Zero data leakage verified between `train.jsonl`, `val.jsonl`, and `test.jsonl`.
- [ ] Soft-KL distilled `roberta-base` achieves **>= 88% Top-1 agreement** with Gemini Flash and lower Jensen-Shannon Divergence than the Hard-CE baseline.
- [ ] FastAPI server runs cleanly on CPU (`uvicorn src.serving.app:app`) with **p50 latency < 40 ms** per query.
- [ ] `README.md` includes the architecture overview, exact evaluation table (Soft-KL vs. Hard-CE), latency/cost benchmark table (Gemini Flash vs. FastAPI CPU), sample API request/response, and instructions to reproduce.