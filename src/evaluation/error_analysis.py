"""Export qualitative error analysis comparing Teacher vs. Soft-KL vs. Hard-CE."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml
from scipy.spatial.distance import jensenshannon

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.evaluate import load_test_records, predict_probs, safe_norm


def build_prediction_rows(
    test_file: Path,
    soft_kl_dir: Path,
    hard_ce_dir: Path,
    labels: List[str],
    max_length: int,
) -> List[Dict[str, Any]]:
    records = load_test_records(test_file)
    teacher_probs = safe_norm(np.array([r["probabilities"] for r in records], dtype=np.float64))
    soft_probs = predict_probs(soft_kl_dir, test_file, max_length=max_length)
    s_safe = safe_norm(soft_probs)

    has_hard = hard_ce_dir.exists()
    hard_probs = predict_probs(hard_ce_dir, test_file, max_length=max_length) if has_hard else None
    h_safe = safe_norm(hard_probs) if hard_probs is not None else None

    rows: List[Dict[str, Any]] = []
    for i, rec in enumerate(records):
        soft_pred = int(np.argmax(soft_probs[i]))
        row: Dict[str, Any] = {
            "query_id": rec["query_id"],
            "query": rec["query"],
            "teacher_probabilities": rec["probabilities"],
            "teacher_label": rec["hard_label"],
            "teacher_label_name": rec["hard_label_name"],
            "teacher_reasoning": rec.get("reasoning", ""),
            "soft_kl_probabilities": [round(float(x), 4) for x in soft_probs[i]],
            "soft_kl_label": soft_pred,
            "soft_kl_label_name": labels[soft_pred],
            "soft_kl_jsd": round(float(jensenshannon(teacher_probs[i], s_safe[i])), 5),
        }
        if hard_probs is not None and h_safe is not None:
            hard_pred = int(np.argmax(hard_probs[i]))
            row["hard_ce_probabilities"] = [round(float(x), 4) for x in hard_probs[i]]
            row["hard_ce_label"] = hard_pred
            row["hard_ce_label_name"] = labels[hard_pred]
            row["hard_ce_jsd"] = round(float(jensenshannon(teacher_probs[i], h_safe[i])), 5)
        rows.append(row)
    return rows


def fmt_probs(probs: List[float], labels: List[str]) -> str:
    return ", ".join(f"{lbl[:5]}={p:.2f}" for lbl, p in zip(labels, probs))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate qualitative error analysis report.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--predictions_file", type=str, default=None)
    parser.add_argument("--soft_kl_dir", type=str, default=None)
    parser.add_argument("--hard_ce_dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--num_examples", type=int, default=15)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    labels: List[str] = list(cfg["labels"])
    max_length = int(cfg["student"].get("max_length", 64))
    test_file = Path(args.test_file or Path(cfg["paths"]["processed_dir"]) / "test.jsonl")
    reports_dir = Path(cfg["paths"]["reports_dir"])
    preds_file = Path(args.predictions_file or reports_dir / "test_predictions.jsonl")
    soft_kl_dir = Path(args.soft_kl_dir or Path(cfg["paths"]["model_dir"]) / "roberta_soft_kl")
    hard_ce_dir = Path(args.hard_ce_dir or Path(cfg["paths"]["model_dir"]) / "roberta_hard_ce")
    output_path = Path(args.output or reports_dir / "error_analysis.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if preds_file.exists():
        rows = [json.loads(line) for line in open(preds_file, encoding="utf-8") if line.strip()]
    else:
        rows = build_prediction_rows(test_file, soft_kl_dir, hard_ce_dir, labels, max_length)

    disagreements = [r for r in rows if r["teacher_label"] != r["soft_kl_label"]]
    ambiguous = sorted(
        [r for r in rows if max(r["teacher_probabilities"]) < 0.70],
        key=lambda r: max(r["teacher_probabilities"]),
    )
    high_conf_agree = [
        r for r in rows if r["teacher_label"] == r["soft_kl_label"] and max(r["teacher_probabilities"]) >= 0.85
    ]

    selected: List[Dict[str, Any]] = []
    seen_ids = set()
    for pool, limit in ((disagreements, 6), (ambiguous, 7), (high_conf_agree, 2)):
        for r in pool:
            if len(selected) >= args.num_examples:
                break
            if r["query_id"] not in seen_ids:
                selected.append(r)
                seen_ids.add(r["query_id"])
                if len([x for x in selected if x in pool]) >= limit:
                    break

    # Fill up to num_examples if fewer than requested
    for r in rows:
        if len(selected) >= args.num_examples:
            break
        if r["query_id"] not in seen_ids:
            selected.append(r)
            seen_ids.add(r["query_id"])

    lines: List[str] = [
        "# Qualitative Error & Ambiguity Analysis",
        "",
        f"- **Test queries analyzed:** {len(rows)}",
        f"- **Teacher vs. Soft-KL disagreements:** {len(disagreements)} ({100.0 * len(disagreements) / max(1, len(rows)):.1f}%)",
        f"- **Ambiguous queries (teacher top-1 < 0.70):** {len(ambiguous)} ({100.0 * len(ambiguous) / max(1, len(rows)):.1f}%)",
        "",
        "## Selected Sample Comparisons",
        "",
    ]

    for idx, r in enumerate(selected, start=1):
        tag = "Disagreement" if r["teacher_label"] != r["soft_kl_label"] else (
            "Ambiguous" if max(r["teacher_probabilities"]) < 0.70 else "High-Confidence Match"
        )
        lines.append(f"### {idx}. `{r['query']}` (`{r['query_id']}` — {tag})")
        lines.append(f"- **Teacher ({r['teacher_label_name']}):** `{fmt_probs(r['teacher_probabilities'], labels)}`")
        lines.append(
            f"- **Soft-KL ({r['soft_kl_label_name']}, JSD={r['soft_kl_jsd']:.4f}):** "
            f"`{fmt_probs(r['soft_kl_probabilities'], labels)}`"
        )
        if "hard_ce_probabilities" in r:
            lines.append(
                f"- **Hard-CE ({r['hard_ce_label_name']}, JSD={r['hard_ce_jsd']:.4f}):** "
                f"`{fmt_probs(r['hard_ce_probabilities'], labels)}`"
            )
        if r.get("teacher_reasoning"):
            lines.append(f"- **Teacher Reasoning:** {r['teacher_reasoning']}")
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Wrote {len(selected)} sample analyses to {output_path}")


if __name__ == "__main__":
    main()
