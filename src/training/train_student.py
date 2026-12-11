"""Train RoBERTa-base student model via soft-label KL divergence or hard-label CE."""

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.dataset import IntentDistillationDataset
from src.training.losses import SoftKLDivLoss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.inference_mode()
def evaluate_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Compute validation KL (T=1), CE, Top-1 agreement, Macro-F1, and mean JSD."""
    model.eval()
    kl_criterion = SoftKLDivLoss(temperature=1.0, alpha=1.0)

    total_kl = 0.0
    total_ce = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []
    jsd_scores: List[float] = []

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        soft_labels = batch["soft_labels"].to(device)
        hard_labels = batch["hard_label"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        bs = input_ids.size(0)
        total_kl += kl_criterion(logits, soft_labels).item() * bs
        total_ce += F.cross_entropy(logits, hard_labels).item() * bs
        total_samples += bs

        student_probs = F.softmax(logits, dim=-1).cpu().numpy()
        teacher_probs = soft_labels.cpu().numpy()
        preds = np.argmax(student_probs, axis=-1)
        targets = hard_labels.cpu().numpy()

        all_preds.extend(preds.tolist())
        all_targets.extend(targets.tolist())

        for p_t, q_s in zip(teacher_probs, student_probs):
            p_t_safe = np.clip(p_t, 1e-12, 1.0)
            q_s_safe = np.clip(q_s, 1e-12, 1.0)
            p_t_safe /= p_t_safe.sum()
            q_s_safe /= q_s_safe.sum()
            jsd_scores.append(float(jensenshannon(p_t_safe, q_s_safe)))

    top1_agreement = float(np.mean(np.array(all_preds) == np.array(all_targets)))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))

    return {
        "val_kl": round(total_kl / max(1, total_samples), 5),
        "val_ce": round(total_ce / max(1, total_samples), 5),
        "val_top1_agreement": round(top1_agreement, 4),
        "val_macro_f1": round(macro_f1, 4),
        "val_jsd": round(float(np.mean(jsd_scores)), 5),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RoBERTa student for intent classification.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--mode", type=str, choices=["soft_kl", "hard_ce"], default="soft_kl")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    labels: List[str] = list(cfg["labels"])
    student_cfg = cfg["student"]

    model_name = args.model_name or student_cfg["model_name"]
    max_length = int(args.max_length or student_cfg.get("max_length", 64))
    temperature = float(args.temperature if args.temperature is not None else student_cfg.get("temperature", 2.0))
    alpha = float(args.alpha if args.alpha is not None else student_cfg.get("alpha", 1.0))
    epochs = int(args.epochs or student_cfg.get("epochs", 5))
    batch_size = int(args.batch_size or student_cfg.get("batch_size", 32))
    lr = float(args.lr or student_cfg.get("learning_rate", 2e-5))
    weight_decay = float(student_cfg.get("weight_decay", 0.01))
    warmup_ratio = float(student_cfg.get("warmup_ratio", 0.1))

    processed_dir = Path(cfg["paths"]["processed_dir"])
    default_out = Path(cfg["paths"]["model_dir"]) / f"roberta_{args.mode}"
    output_dir = Path(args.output_dir or default_out)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    use_fp16 = bool(args.fp16 and device.type == "cuda")
    print(
        f"Training mode={args.mode} | model={model_name} | device={device} | fp16={use_fp16} | "
        f"epochs={epochs} | batch_size={batch_size} | lr={lr} | T={temperature} | alpha={alpha}"
    )

    id2label = {i: lbl for i, lbl in enumerate(labels)}
    label2id = {lbl: i for i, lbl in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    train_ds = IntentDistillationDataset(
        processed_dir / "train.jsonl",
        tokenizer=tokenizer,
        max_length=max_length,
        max_samples=args.max_train_samples,
    )
    val_ds = IntentDistillationDataset(
        processed_dir / "val.jsonl",
        tokenizer=tokenizer,
        max_length=max_length,
        max_samples=args.max_val_samples,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    kl_criterion = SoftKLDivLoss(temperature=temperature, alpha=alpha)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_metric = float("inf") if args.mode == "soft_kl" else -1.0
    best_epoch = 0
    history: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch in progress:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            soft_labels = batch["soft_labels"].to(device)
            hard_labels = batch["hard_label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                if args.mode == "soft_kl":
                    loss = kl_criterion(logits, soft_labels, hard_labels=hard_labels)
                else:
                    loss = F.cross_entropy(logits, hard_labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            bs = input_ids.size(0)
            running_loss += loss.item() * bs
            seen += bs
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = round(running_loss / max(1, seen), 5)
        val_metrics = evaluate_validation(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)

        improved = (
            val_metrics["val_kl"] < best_metric
            if args.mode == "soft_kl"
            else val_metrics["val_macro_f1"] > best_metric
        )
        if improved:
            best_metric = val_metrics["val_kl"] if args.mode == "soft_kl" else val_metrics["val_macro_f1"]
            best_epoch = epoch
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_kl={val_metrics['val_kl']:.4f} | val_jsd={val_metrics['val_jsd']:.4f} | "
            f"val_acc={val_metrics['val_top1_agreement']:.4f} | val_f1={val_metrics['val_macro_f1']:.4f}"
            + (" [BEST]" if improved else "")
        )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    summary = {
        "mode": args.mode,
        "model_name": model_name,
        "device": str(device),
        "fp16": use_fp16,
        "temperature": temperature if args.mode == "soft_kl" else None,
        "alpha": alpha if args.mode == "soft_kl" else None,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "elapsed_seconds": elapsed_s,
        "history": history,
    }
    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Finished {args.mode} in {elapsed_s}s. Best epoch={best_epoch}. Saved to {output_dir}")


if __name__ == "__main__":
    main()
