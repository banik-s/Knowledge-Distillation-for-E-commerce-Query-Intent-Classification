"""Generate calibrated soft probability distributions using Gemini Flash."""

import argparse
import csv
import json
import math
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sklearn.model_selection import train_test_split
from tqdm import tqdm


class IntentProbabilities(BaseModel):
    transactional: float = Field(..., description="Probability of transactional intent")
    informational: float = Field(..., description="Probability of informational intent")
    comparison: float = Field(..., description="Probability of comparison intent")
    navigational: float = Field(..., description="Probability of navigational intent")
    support: float = Field(..., description="Probability of support intent")


class TeacherResponse(BaseModel):
    reasoning: str = Field(..., description="Brief 1-sentence rationale for the intent distribution")
    probabilities: IntentProbabilities


class BatchTeacherItem(BaseModel):
    query_id: str = Field(..., description="Exact query_id from the input batch")
    reasoning: str = Field(..., description="Brief 1-sentence rationale for the intent distribution")
    probabilities: IntentProbabilities


class BatchTeacherResponse(BaseModel):
    items: List[BatchTeacherItem]


SYSTEM_PROMPT = """You are an expert e-commerce search intent classifier.
Given a user search query, output a calibrated probability distribution over 5 mutually exclusive intent classes whose probabilities sum to 1.0, along with a brief 1-sentence reasoning.

Intent Taxonomy:
0. transactional: User intends to buy, browse products to purchase, or check deals/prices.
1. informational: User wants to learn how a product works, sizing, specs, care, or general advice before buying.
2. comparison: User is explicitly comparing products, brands, or specifications.
3. navigational: User is trying to reach a specific brand page, store, account page, or portal.
4. support: User needs post-purchase help, returns, tracking, warranty, cancellation, or troubleshooting.

Calibration rules:
- For clear single-intent queries, assign high probability (e.g., 0.85-0.96) to the primary intent and small residual mass to plausible secondary intents.
- For genuinely ambiguous or multi-intent queries (e.g., asking for reviews + price, return portal login, clearance section, or cheaper alternatives to buy), split probability mass realistically across the relevant intents.
- Probabilities must be non-negative and sum to 1.0.

Few-shot examples:

Query: "buy sony wh-1000xm5 black"
Output: {"reasoning": "The user explicitly wants to purchase a specific headphone model and color.", "probabilities": {"transactional": 0.93, "informational": 0.03, "comparison": 0.01, "navigational": 0.02, "support": 0.01}}

Query: "how does active noise cancellation work"
Output: {"reasoning": "The user is asking a conceptual question about audio technology prior to any purchase.", "probabilities": {"transactional": 0.04, "informational": 0.91, "comparison": 0.03, "navigational": 0.01, "support": 0.01}}

Query: "nike vs adidas running shoes"
Output: {"reasoning": "The user is explicitly comparing two brands of running shoes.", "probabilities": {"transactional": 0.15, "informational": 0.05, "comparison": 0.78, "navigational": 0.01, "support": 0.01}}

Query: "amazon return center login"
Output: {"reasoning": "The user is navigating to Amazon's login portal specifically to handle a return.", "probabilities": {"transactional": 0.02, "informational": 0.05, "comparison": 0.01, "navigational": 0.54, "support": 0.38}}

Query: "cheaper alternative to dyson v15 detect vacuum to buy"
Output: {"reasoning": "The user wants to buy a product while implicitly comparing budget alternatives against a named model.", "probabilities": {"transactional": 0.56, "informational": 0.09, "comparison": 0.33, "navigational": 0.01, "support": 0.01}}
"""


def postprocess_probabilities(
    raw_probs: Dict[str, float], labels: List[str]
) -> Tuple[List[float], int, str, float]:
    """Clamp negatives, normalize to sum 1.0, and compute hard label + Shannon entropy."""
    vals = [max(0.0, float(raw_probs.get(lbl, 0.0))) for lbl in labels]
    total = sum(vals)
    if total <= 0.0:
        probs = [1.0 / len(labels)] * len(labels)
    else:
        probs = [v / total for v in vals]

    # Fix tiny floating-point drift on the max element so sum is tightly 1.0
    probs = [round(p, 6) for p in probs]
    max_idx = max(range(len(probs)), key=lambda i: probs[i])
    diff = round(1.0 - sum(probs), 6)
    probs[max_idx] = round(max(0.0, probs[max_idx] + diff), 6)

    hard_label = int(max(range(len(probs)), key=lambda i: probs[i]))
    hard_label_name = labels[hard_label]
    entropy = float(-sum(p * math.log(p) for p in probs if p > 0.0))
    return probs, hard_label, hard_label_name, round(entropy, 6)


def mock_teacher_predict(query: str, labels: List[str]) -> Tuple[Dict[str, float], str, float, int, int]:
    """Deterministic offline heuristic for --dry_run pipeline verification only."""
    q = query.lower()
    scores = {lbl: 0.04 for lbl in labels}

    if any(k in q for k in (" vs ", "compare ", "which is better", "difference between", "pros and cons", "better than", "alternative")):
        scores["comparison"] += 0.72
    if any(k in q for k in ("how ", "what ", "guide", "specs", "meaning of", "worth buying", "review")):
        scores["informational"] += 0.68
    if any(k in q for k in ("login", "sign in", "official", "homepage", "store locator", "outlet", "portal", "wishlist", "cart", "com ", "go to")):
        scores["navigational"] += 0.72
    if any(k in q for k in ("return", "track", "cancel", "refund", "warranty", "missing", "exchange", "support", "troubleshooting", "not working", "not turning on")):
        scores["support"] += 0.72
    if any(k in q for k in ("buy", "price", "deal", "order", "cheap", "discount", "shop", "under ", "sale", "clearance")):
        scores["transactional"] += 0.72

    if sum(scores.values()) <= 0.25:
        scores["transactional"] += 0.72

    reasoning = f"Dry-run heuristic classification for query: {query[:60]}."
    return scores, reasoning, 12.5, 180, 45


def create_genai_client(api_key: str):
    """Instantiate google-genai client cleanly."""
    from google import genai

    return genai.Client(api_key=api_key)


def _is_daily_quota_error(err_msg: str) -> bool:
    low = err_msg.lower()
    return ("429" in low or "resource_exhausted" in low) and ("perday" in low or "daily" in low)


def _retry_backoff_seconds(exc: Exception, attempt: int) -> float:
    msg = str(exc)
    low = msg.lower()
    if "429" in low or "resource_exhausted" in low:
        return min(65.0, 15.0 * (attempt + 1) + random.uniform(1.0, 4.0))
    return min(30.0, (2 ** attempt) + random.uniform(0.1, 0.8))


def _build_gen_config(temperature: float, response_schema: Any):
    from google.genai import types

    config_kwargs: Dict[str, Any] = {
        "system_instruction": SYSTEM_PROMPT,
        "temperature": temperature,
        "response_mime_type": "application/json",
        "response_schema": response_schema,
    }
    if hasattr(types, "ThinkingConfig"):
        config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**config_kwargs)


def call_gemini_teacher(
    client: Any,
    model_name: str,
    temperature: float,
    query: str,
    max_retries: int = 5,
) -> Tuple[Dict[str, float], str, float, int, int, int]:
    """Call Gemini Flash with structured JSON output and smart 429 backoff."""
    gen_config = _build_gen_config(temperature, TeacherResponse)

    last_err: Optional[Exception] = None
    retries_used = 0
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=f'Classify this e-commerce search query: "{query}"',
                config=gen_config,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            parsed = getattr(response, "parsed", None)
            if parsed is not None:
                raw_probs = parsed.probabilities.model_dump()
                reasoning = parsed.reasoning.strip()
            else:
                data = json.loads(response.text)
                validated = TeacherResponse(**data)
                raw_probs = validated.probabilities.model_dump()
                reasoning = validated.reasoning.strip()

            usage = getattr(response, "usage_metadata", None)
            in_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
            return raw_probs, reasoning, latency_ms, in_tokens, out_tokens, retries_used
        except Exception as exc:
            last_err = exc
            print(f"[Attempt {attempt + 1}/{max_retries}] Error for '{query[:40]}': {exc}", flush=True)
            if _is_daily_quota_error(str(exc)):
                raise RuntimeError(f"Daily quota exhausted: {exc}") from exc
            retries_used += 1
            if attempt == max_retries - 1:
                break
            time.sleep(_retry_backoff_seconds(exc, attempt))

    raise RuntimeError(f"Failed after {max_retries} attempts for query '{query}': {last_err}")


def call_gemini_teacher_batch(
    client: Any,
    model_name: str,
    temperature: float,
    batch_rows: List[Dict[str, str]],
    max_retries: int = 5,
) -> Tuple[Dict[str, Tuple[Dict[str, float], str]], float, int, int, int]:
    """Classify a batch of queries in one structured JSON Gemini Flash call."""
    gen_config = _build_gen_config(temperature, BatchTeacherResponse)
    payload_json = json.dumps(batch_rows, ensure_ascii=False)
    prompt = (
        f"Classify each of the following {len(batch_rows)} e-commerce search queries independently. "
        "Return an object with key 'items' containing exactly one entry per input query_id, "
        "preserving the exact query_id string.\n\n"
        f"Queries:\n{payload_json}"
    )
    valid_ids = {r["query_id"] for r in batch_rows}

    last_err: Optional[Exception] = None
    retries_used = 0
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=gen_config,
            )
            batch_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            parsed = getattr(response, "parsed", None)
            if parsed is not None:
                items = parsed.items
            else:
                data = json.loads(response.text)
                validated = BatchTeacherResponse(**data)
                items = validated.items

            results: Dict[str, Tuple[Dict[str, float], str]] = {}
            for item in items:
                if item.query_id in valid_ids and item.query_id not in results:
                    results[item.query_id] = (item.probabilities.model_dump(), item.reasoning.strip())

            if not results:
                raise ValueError("Batch response contained zero matching query_ids.")

            per_query_latency = round(batch_latency_ms / len(results), 2)
            usage = getattr(response, "usage_metadata", None)
            in_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
            return results, per_query_latency, in_tokens, out_tokens, retries_used
        except Exception as exc:
            last_err = exc
            first_id = batch_rows[0]["query_id"]
            print(f"[Batch {first_id} attempt {attempt + 1}/{max_retries}] Error: {exc}", flush=True)
            if _is_daily_quota_error(str(exc)):
                raise RuntimeError(f"Daily quota exhausted: {exc}") from exc
            retries_used += 1
            if attempt == max_retries - 1:
                break
            time.sleep(_retry_backoff_seconds(exc, attempt))

    raise RuntimeError(f"Batch failed after {max_retries} attempts: {last_err}")


def load_raw_queries(input_path: Path, limit: Optional[int]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with open(input_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({"query_id": row["query_id"], "query": row["query"]})
    if limit is not None:
        rows = rows[:limit]
    return rows


def load_checkpoint(checkpoint_path: Path) -> Dict[str, Dict[str, Any]]:
    existing: Dict[str, Dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return existing
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            existing[rec["query_id"]] = rec
    return existing


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def stratified_split_records(
    records: List[Dict[str, Any]], seed: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Perform 80/10/10 stratified split on hard_label and verify zero leakage."""
    if len(records) < 10:
        # Handle tiny smoke-test runs (--limit < 10) cleanly without failing sklearn split
        n_val = max(1, len(records) // 10) if len(records) >= 3 else 0
        n_test = max(1, len(records) // 10) if len(records) >= 2 else 0
        n_train = len(records) - n_val - n_test
        train_recs = records[:n_train]
        val_recs = records[n_train : n_train + n_val]
        test_recs = records[n_train + n_val :]
    else:
        y = [rec["hard_label"] for rec in records]
        counts = Counter(y)
        can_stratify_first = all(c >= 2 for c in counts.values())

        train_recs, temp_recs = train_test_split(
            records,
            test_size=0.2,
            random_state=seed,
            stratify=y if can_stratify_first else None,
        )

        y_temp = [rec["hard_label"] for rec in temp_recs]
        temp_counts = Counter(y_temp)
        can_stratify_second = len(temp_recs) >= 4 and all(c >= 2 for c in temp_counts.values())

        val_recs, test_recs = train_test_split(
            temp_recs,
            test_size=0.5,
            random_state=seed,
            stratify=y_temp if can_stratify_second else None,
        )

    # Leakage and schema integrity assertions
    train_ids = {r["query_id"] for r in train_recs}
    val_ids = {r["query_id"] for r in val_recs}
    test_ids = {r["query_id"] for r in test_recs}
    assert not (train_ids & val_ids), "query_id overlap between train and val!"
    assert not (train_ids & test_ids), "query_id overlap between train and test!"
    assert not (val_ids & test_ids), "query_id overlap between val and test!"

    train_q = {r["query"].lower().strip() for r in train_recs}
    val_q = {r["query"].lower().strip() for r in val_recs}
    test_q = {r["query"].lower().strip() for r in test_recs}
    assert not (train_q & val_q), "query text overlap between train and val!"
    assert not (train_q & test_q), "query text overlap between train and test!"
    assert not (val_q & test_q), "query text overlap between val and test!"

    for split_name, split_recs in (("train", train_recs), ("val", val_recs), ("test", test_recs)):
        for r in split_recs:
            probs = r["probabilities"]
            assert len(probs) == 5, f"Expected 5 probabilities in {split_name}, got {len(probs)}"
            assert all(p >= 0.0 for p in probs), f"Negative probability in {split_name}"
            assert abs(sum(probs) - 1.0) <= 1e-4, f"Probabilities do not sum to 1.0 in {split_name}: {sum(probs)}"

    return train_recs, val_recs, test_recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate soft labels with Gemini Flash.")
    parser.add_argument("--input", type=str, default="data/raw/queries.csv")
    parser.add_argument("--output", type=str, default="data/processed/")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--max_concurrency", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=25)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    load_dotenv()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    labels: List[str] = list(cfg["labels"])
    model_name: str = cfg["teacher"]["model_name"]
    temperature: float = float(cfg["teacher"].get("temperature", 0.0))
    max_concurrency: int = int(args.max_concurrency or cfg["teacher"].get("max_concurrency", 10))

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "teacher_labels_all.jsonl"

    raw_rows = load_raw_queries(input_path, args.limit)
    existing = load_checkpoint(checkpoint_path)
    pending = [row for row in raw_rows if row["query_id"] not in existing]

    print(
        f"Total target queries: {len(raw_rows)} | Already checkpointed: {len(existing)} | "
        f"Pending: {len(pending)} | batch_size={args.batch_size}",
        flush=True,
    )

    client = None
    if pending and not args.dry_run:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Add it to .env or environment variables, or use --dry_run for offline testing."
            )
        client = create_genai_client(api_key)

    lock = threading.Lock()
    latencies: List[float] = []
    total_in_tokens = 0
    total_out_tokens = 0
    total_retries = 0
    newly_labeled_count = 0
    failures: List[Dict[str, str]] = []

    def save_record(
        row: Dict[str, str], raw_probs: Dict[str, float], reasoning: str, latency_ms: float
    ) -> Dict[str, Any]:
        nonlocal newly_labeled_count
        probs, hard_label, hard_label_name, entropy = postprocess_probabilities(raw_probs, labels)
        record = {
            "query_id": row["query_id"],
            "query": row["query"],
            "probabilities": probs,
            "hard_label": hard_label,
            "hard_label_name": hard_label_name,
            "entropy": entropy,
            "reasoning": reasoning,
            "teacher_latency_ms": latency_ms,
        }
        with open(checkpoint_path, "a", encoding="utf-8") as cf:
            cf.write(json.dumps(record, ensure_ascii=False) + "\n")
            cf.flush()
        latencies.append(latency_ms)
        existing[row["query_id"]] = record
        newly_labeled_count += 1
        return record

    def process_one(row: Dict[str, str]) -> int:
        nonlocal total_in_tokens, total_out_tokens, total_retries
        if args.dry_run:
            raw_probs, reasoning, latency_ms, in_tok, out_tok = mock_teacher_predict(row["query"], labels)
            retries = 0
        else:
            raw_probs, reasoning, latency_ms, in_tok, out_tok, retries = call_gemini_teacher(
                client=client,
                model_name=model_name,
                temperature=temperature,
                query=row["query"],
            )
        with lock:
            save_record(row, raw_probs, reasoning, latency_ms)
            total_in_tokens += in_tok
            total_out_tokens += out_tok
            total_retries += retries
        return 1

    def process_batch(batch_rows: List[Dict[str, str]]) -> int:
        nonlocal total_in_tokens, total_out_tokens, total_retries
        if args.dry_run:
            results: Dict[str, Tuple[Dict[str, float], str]] = {}
            in_tok = 0
            out_tok = 0
            for r in batch_rows:
                rp, rsn, _, it, ot = mock_teacher_predict(r["query"], labels)
                results[r["query_id"]] = (rp, rsn)
                in_tok += it
                out_tok += ot
            per_query_latency = 12.5
            retries = 0
        else:
            results, per_query_latency, in_tok, out_tok, retries = call_gemini_teacher_batch(
                client=client,
                model_name=model_name,
                temperature=temperature,
                batch_rows=batch_rows,
            )

        saved = 0
        with lock:
            for r in batch_rows:
                qid = r["query_id"]
                if qid in results:
                    rp, rsn = results[qid]
                    save_record(r, rp, rsn, per_query_latency)
                    saved += 1
                else:
                    failures.append({"query_id": qid, "query": r["query"], "error": "Missing from batch response"})
            total_in_tokens += in_tok
            total_out_tokens += out_tok
            total_retries += retries
        return saved

    if pending:
        if args.batch_size <= 1:
            workers = min(max_concurrency, len(pending)) if not args.dry_run else min(4, len(pending))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {executor.submit(process_one, row): row for row in pending}
                for future in tqdm(as_completed(future_map), total=len(pending), desc="Teacher labeling"):
                    row = future_map[future]
                    try:
                        future.result()
                    except Exception as exc:
                        with lock:
                            failures.append({"query_id": row["query_id"], "query": row["query"], "error": str(exc)})
        else:
            batches = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
            workers = min(max_concurrency, len(batches)) if not args.dry_run else min(4, len(batches))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {executor.submit(process_batch, b): b for b in batches}
                completed_batches = 0
                for future in tqdm(as_completed(future_map), total=len(batches), desc="Teacher batches"):
                    batch = future_map[future]
                    completed_batches += 1
                    try:
                        saved = future.result()
                        print(
                            f"Batch {completed_batches}/{len(batches)} complete (+{saved} queries, total saved={len(existing)})",
                            flush=True,
                        )
                    except Exception as exc:
                        with lock:
                            for r in batch:
                                failures.append({"query_id": r["query_id"], "query": r["query"], "error": str(exc)})

    if failures:
        print(f"WARNING: {len(failures)} queries failed. Re-run to resume from checkpoint.", flush=True)
        for fail in failures[:5]:
            print(f"  Failed {fail['query_id']}: {fail['error']}", flush=True)

    # Assemble ordered records matching raw_rows
    ordered_records = [existing[row["query_id"]] for row in raw_rows if row["query_id"] in existing]
    assert len(ordered_records) > 0, "No labeled records available to split."

    train_recs, val_recs, test_recs = stratified_split_records(ordered_records, seed=seed)
    write_jsonl(output_dir / "train.jsonl", train_recs)
    write_jsonl(output_dir / "val.jsonl", val_recs)
    write_jsonl(output_dir / "test.jsonl", test_recs)

    if not args.dry_run:
        splits_dir = Path("data/splits")
        splits_dir.mkdir(parents=True, exist_ok=True)
        with open(splits_dir / "split_indices.json", "w", encoding="utf-8") as sf:
            json.dump(
                {
                    "train": [r["query_id"] for r in train_recs],
                    "val": [r["query_id"] for r in val_recs],
                    "test": [r["query_id"] for r in test_recs],
                },
                sf,
                indent=2,
            )

    all_latencies = [r["teacher_latency_ms"] for r in ordered_records]
    ambiguous_count = sum(1 for r in ordered_records if max(r["probabilities"]) < 0.70)
    class_dist = dict(Counter(r["hard_label_name"] for r in ordered_records))

    # Gemini 2.5 Flash standard reference pricing ($0.30 / 1M input, $2.50 / 1M output)
    est_cost_usd = (total_in_tokens / 1_000_000) * 0.30 + (total_out_tokens / 1_000_000) * 2.50

    stats = {
        "model_name": model_name if not args.dry_run else "dry_run_heuristic",
        "dry_run": args.dry_run,
        "batch_size": args.batch_size,
        "total_labeled": len(ordered_records),
        "newly_labeled_this_run": newly_labeled_count,
        "failed_this_run": len(failures),
        "retries_this_run": total_retries,
        "splits": {
            "train": len(train_recs),
            "val": len(val_recs),
            "test": len(test_recs),
        },
        "class_distribution": class_dist,
        "mean_entropy": round(float(np.mean([r["entropy"] for r in ordered_records])), 4),
        "ambiguous_queries_top1_lt_0_70": ambiguous_count,
        "ambiguous_pct": round(100.0 * ambiguous_count / len(ordered_records), 2),
        "latency_ms": {
            "mean": round(float(np.mean(all_latencies)), 2),
            "p50": round(float(np.percentile(all_latencies, 50)), 2),
            "p95": round(float(np.percentile(all_latencies, 95)), 2),
        },
        "tokens_this_run": {
            "input_tokens": total_in_tokens,
            "output_tokens": total_out_tokens,
            "avg_input_per_query": round(total_in_tokens / max(1, newly_labeled_count), 2),
            "avg_output_per_query": round(total_out_tokens / max(1, newly_labeled_count), 2),
            "estimated_cost_usd_this_run": round(est_cost_usd, 6),
        },
    }

    if args.dry_run:
        stats_path = output_dir / "teacher_stats.json"
    else:
        reports_dir = Path(cfg["paths"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        stats_path = reports_dir / "teacher_stats.json"

    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"Saved splits to {output_dir}: train={len(train_recs)}, val={len(val_recs)}, test={len(test_recs)}")
    print(f"Class distribution: {class_dist}")
    print(f"Ambiguous queries (top-1 < 0.70): {ambiguous_count}/{len(ordered_records)} ({stats['ambiguous_pct']}%)")
    print(f"Saved stats to {stats_path}")


if __name__ == "__main__":
    main()
