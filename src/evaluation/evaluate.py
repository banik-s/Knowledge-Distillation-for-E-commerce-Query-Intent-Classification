"""Evaluate distilled student models against Gemini Flash teacher on the test split."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn.functional as F
import yaml
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.dataset import IntentDistillationDataset


def load_test_records(test_file: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def safe_norm(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0)
    return clipped / clipped.sum(axis=-1, keepdims=True)


@torch.inference_mode()
def predict_probs(
    model_dir: Path,
    test_file: Path,
    max_length: int = 64,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Load saved student checkpoint and return [N, C] probability array on test_file."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    ds = IntentDistillationDataset(test_file, tokenizer=tokenizer, max_length=max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_probs: List[np.ndarray] = []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)

    return np.vstack(all_probs)


def compute_metrics(
    teacher_probs: np.ndarray,
    student_probs: np.ndarray,
    labels: List[str],
    ambiguous_threshold: float = 0.70,
) -> Dict[str, Any]:
    """Compute Top-1 agreement, F1s, JSD, KL divergence, and ambiguous-query metrics."""
    t_safe = safe_norm(teacher_probs)
    s_safe = safe_norm(student_probs)

    t_hard = np.argmax(t_safe, axis=-1)
    s_hard = np.argmax(s_safe, axis=-1)

    top1_agreement = float(np.mean(t_hard == s_hard))
    macro_f1 = float(f1_score(t_hard, s_hard, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(t_hard, s_hard, average="weighted", zero_division=0))

    # scipy jensenshannon returns sqrt(JSD); square it for JSD divergence, or report distance consistently.
    # Use jensenshannon() distance (bounded in [0, 1] with base 2 or [0, sqrt(ln 2)]) per planning.md.
    jsd_vals = np.array([float(jensenshannon(p, q)) for p, q in zip(t_safe, s_safe)])
    kl_vals = np.sum(t_safe * (np.log(t_safe) - np.log(s_safe)), axis=-1)

    # Ambiguous subset: teacher top-1 probability < 0.70
    ambig_mask = np.max(teacher_probs, axis=-1) < ambiguous_threshold
    ambig_count = int(np.sum(ambig_mask))
    if ambig_count > 0:
        top2_preds = np.argsort(s_safe[ambig_mask], axis=-1)[:, -2:]
        ambig_top2 = float(
            np.mean([t_idx in top2 for t_idx, top2 in zip(t_hard[ambig_mask], top2_preds)])
        )
        ambig_metrics = {
            "count": ambig_count,
            "top1_agreement": round(float(np.mean(t_hard[ambig_mask] == s_hard[ambig_mask])), 4),
            "top2_accuracy": round(ambig_top2, 4),
            "mean_jsd": round(float(np.mean(jsd_vals[ambig_mask])), 5),
            "mean_kl": round(float(np.mean(kl_vals[ambig_mask])), 5),
        }
    else:
        ambig_metrics = {
            "count": 0,
            "top1_agreement": None,
            "top2_accuracy": None,
            "mean_jsd": None,
            "mean_kl": None,
        }

    pred_dist = {lbl: int(np.sum(s_hard == i)) for i, lbl in enumerate(labels)}

    return {
        "num_samples": int(len(t_hard)),
        "top1_agreement_pct": round(top1_agreement * 100.0, 2),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "mean_jsd": round(float(np.mean(jsd_vals)), 5),
        "mean_kl": round(float(np.mean(kl_vals)), 5),
        "ambiguous_subset": ambig_metrics,
        "predicted_class_distribution": pred_dist,
    }


def plot_confusion_matrix(
    t_hard: np.ndarray,
    s_hard: np.ndarray,
    labels: List[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(t_hard, s_hard, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Soft-KL Student Prediction")
    ax.set_ylabel("Gemini Flash Teacher (Reference)")
    ax.set_title("Teacher vs. Soft-KL Student Confusion Matrix")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_class_distribution(
    teacher_dist: Dict[str, int],
    soft_dist: Dict[str, int],
    hard_dist: Optional[Dict[str, int]],
    labels: List[str],
    out_path: Path,
) -> None:
    x = np.arange(len(labels))
    series = [("Gemini Flash Teacher", teacher_dist), ("Soft-KL Student", soft_dist)]
    if hard_dist is not None:
        series.append(("Hard-CE Student", hard_dist))

    width = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for idx, (name, dist) in enumerate(series):
        counts = [dist.get(lbl, 0) for lbl in labels]
        offset = (idx - (len(series) - 1) / 2.0) * width
        ax.bar(x + offset, counts, width=width, label=name)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("Query Count (Test Split)")
    ax.set_title("Intent Class Distribution: Teacher vs. Student Models")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate student models on test set.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--test_file", type=str, default=None)
    parser.add_argument("--soft_kl_dir", type=str, default=None)
    parser.add_argument("--hard_ce_dir", type=str, default=None)
    parser.add_argument("--reports_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    labels: List[str] = list(cfg["labels"])
    max_length = int(cfg["student"].get("max_length", 64))
    test_file = Path(args.test_file or Path(cfg["paths"]["processed_dir"]) / "test.jsonl")
    model_dir = Path(cfg["paths"]["model_dir"])
    soft_kl_dir = Path(args.soft_kl_dir or model_dir / "roberta_soft_kl")
    hard_ce_dir = Path(args.hard_ce_dir or model_dir / "roberta_hard_ce")
    reports_dir = Path(args.reports_dir or cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not soft_kl_dir.exists():
        raise FileNotFoundError(
            f"Soft-KL model directory not found: {soft_kl_dir}. Train in Colab and extract checkpoints first."
        )

    records = load_test_records(test_file)
    teacher_probs = np.array([rec["probabilities"] for rec in records], dtype=np.float64)
    teacher_hard = np.argmax(teacher_probs, axis=-1)
    teacher_dist = {lbl: int(np.sum(teacher_hard == i)) for i, lbl in enumerate(labels)}

    soft_probs = predict_probs(soft_kl_dir, test_file, max_length=max_length, batch_size=args.batch_size)
    soft_metrics = compute_metrics(teacher_probs, soft_probs, labels=labels)

    hard_probs: Optional[np.ndarray] = None
    hard_metrics: Optional[Dict[str, Any]] = None
    if hard_ce_dir.exists():
        hard_probs = predict_probs(hard_ce_dir, test_file, max_length=max_length, batch_size=args.batch_size)
        hard_metrics = compute_metrics(teacher_probs, hard_probs, labels=labels)
    else:
        print(f"Note: Hard-CE directory not found at {hard_ce_dir}; evaluating Soft-KL only.")

    results: Dict[str, Any] = {
        "test_file": str(test_file),
        "num_test_queries": len(records),
        "teacher_class_distribution": teacher_dist,
        "soft_kl": soft_metrics,
        "hard_ce": hard_metrics,
    }

    metrics_path = reports_dir / "eval_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save per-query test predictions for error analysis
    preds_path = reports_dir / "test_predictions.jsonl"
    t_safe = safe_norm(teacher_probs)
    s_safe = safe_norm(soft_probs)
    h_safe = safe_norm(hard_probs) if hard_probs is not None else None

    with open(preds_path, "w", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            soft_p = [round(float(x), 6) for x in soft_probs[i]]
            soft_pred = int(np.argmax(soft_probs[i]))
            row: Dict[str, Any] = {
                "query_id": rec["query_id"],
                "query": rec["query"],
                "teacher_probabilities": rec["probabilities"],
                "teacher_label": rec["hard_label"],
                "teacher_label_name": rec["hard_label_name"],
                "teacher_reasoning": rec.get("reasoning", ""),
                "soft_kl_probabilities": soft_p,
                "soft_kl_label": soft_pred,
                "soft_kl_label_name": labels[soft_pred],
                "soft_kl_jsd": round(float(jensenshannon(t_safe[i], s_safe[i])), 5),
            }
            if hard_probs is not None and h_safe is not None:
                hard_p = [round(float(x), 6) for x in hard_probs[i]]
                hard_pred = int(np.argmax(hard_probs[i]))
                row["hard_ce_probabilities"] = hard_p
                row["hard_ce_label"] = hard_pred
                row["hard_ce_label_name"] = labels[hard_pred]
                row["hard_ce_jsd"] = round(float(jensenshannon(t_safe[i], h_safe[i])), 5)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    cm_path = reports_dir / "confusion_matrix.png"
    dist_path = reports_dir / "class_distribution.png"
    plot_confusion_matrix(teacher_hard, np.argmax(soft_probs, axis=-1), labels=labels, out_path=cm_path)
    plot_class_distribution(
        teacher_dist=teacher_dist,
        soft_dist=soft_metrics["predicted_class_distribution"],
        hard_dist=hard_metrics["predicted_class_distribution"] if hard_metrics else None,
        labels=labels,
        out_path=dist_path,
    )

    print("\n=== Evaluation Summary (Test Set) ===")
    print(
        f"Soft-KL | Top-1 Agree: {soft_metrics['top1_agreement_pct']:.2f}% | "
        f"Macro-F1: {soft_metrics['macro_f1']:.4f} | Mean JSD: {soft_metrics['mean_jsd']:.5f} | "
        f"Mean KL: {soft_metrics['mean_kl']:.5f}"
    )
    if hard_metrics:
        print(
            f"Hard-CE | Top-1 Agree: {hard_metrics['top1_agreement_pct']:.2f}% | "
            f"Macro-F1: {hard_metrics['macro_f1']:.4f} | Mean JSD: {hard_metrics['mean_jsd']:.5f} | "
            f"Mean KL: {hard_metrics['mean_kl']:.5f}"
        )
    print(f"Ambiguous subset (<0.70): Soft-KL={soft_metrics['ambiguous_subset']}")
    if hard_metrics:
        print(f"Ambiguous subset (<0.70): Hard-CE={hard_metrics['ambiguous_subset']}")
    print(f"Saved metrics & plots to {reports_dir}")


if __name__ == "__main__":
    main()
