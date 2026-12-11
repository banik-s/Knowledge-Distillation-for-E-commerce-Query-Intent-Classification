"""Unit tests for KL divergence loss, probability normalization, and dataset."""

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.teacher_labeler import postprocess_probabilities
from src.training.dataset import IntentDistillationDataset
from src.training.losses import SoftKLDivLoss


LABELS = ["transactional", "informational", "comparison", "navigational", "support"]


def test_soft_kl_zero_loss_when_student_matches_teacher() -> None:
    probs = torch.tensor(
        [
            [0.70, 0.15, 0.05, 0.05, 0.05],
            [0.10, 0.20, 0.50, 0.10, 0.10],
        ],
        dtype=torch.float32,
    )
    logits = torch.log(probs)
    for temp in (1.0, 2.0, 4.0):
        loss_fn = SoftKLDivLoss(temperature=temp, alpha=1.0)
        loss = loss_fn(logits, probs)
        assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5), f"Expected ~0 loss at T={temp}, got {loss}"


def test_soft_kl_positive_loss_and_gradients() -> None:
    probs = torch.tensor([[0.80, 0.10, 0.05, 0.03, 0.02]], dtype=torch.float32)
    logits = torch.tensor([[0.1, 2.0, 0.3, -0.5, 0.0]], dtype=torch.float32, requires_grad=True)

    loss_fn = SoftKLDivLoss(temperature=2.0, alpha=1.0)
    loss = loss_fn(logits, probs)
    assert loss.item() > 0.1
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_soft_kl_hybrid_alpha() -> None:
    probs = torch.tensor([[0.85, 0.05, 0.05, 0.03, 0.02]], dtype=torch.float32)
    hard = torch.tensor([0], dtype=torch.long)
    logits = torch.log(probs)

    loss_fn = SoftKLDivLoss(temperature=2.0, alpha=0.5)
    loss = loss_fn(logits, probs, hard_labels=hard)
    expected_ce = torch.nn.functional.cross_entropy(logits, hard) * 0.5
    assert torch.isclose(loss, expected_ce, atol=1e-5)


def test_postprocess_probabilities_clamps_normalizes_and_fallback() -> None:
    raw = {
        "transactional": -0.2,
        "informational": 0.6,
        "comparison": 0.3,
        "navigational": 0.1,
        "support": 0.0,
    }
    probs, hard_idx, hard_name, entropy = postprocess_probabilities(raw, LABELS)
    assert len(probs) == 5
    assert all(p >= 0.0 for p in probs)
    assert abs(sum(probs) - 1.0) <= 1e-5
    assert hard_idx == 1
    assert hard_name == "informational"
    assert entropy > 0.0

    # All zeros or negatives should safely fall back to uniform 0.2
    zero_raw = {lbl: -1.0 for lbl in LABELS}
    u_probs, _, _, _ = postprocess_probabilities(zero_raw, LABELS)
    assert all(abs(p - 0.2) <= 1e-5 for p in u_probs)


def test_dataset_output_shapes_and_dtypes(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "sample.jsonl"
    rows = [
        {
            "query_id": "q_1",
            "query": "buy sony headphones",
            "probabilities": [0.9, 0.04, 0.02, 0.02, 0.02],
            "hard_label": 0,
            "hard_label_name": "transactional",
            "entropy": 0.4,
            "reasoning": "Buy intent",
            "teacher_latency_ms": 100.0,
        },
        {
            "query_id": "q_2",
            "query": "nike vs adidas shoes",
            "probabilities": [0.1, 0.05, 0.8, 0.03, 0.02],
            "hard_label": 2,
            "hard_label_name": "comparison",
            "entropy": 0.7,
            "reasoning": "Compare intent",
            "teacher_latency_ms": 100.0,
        },
    ]
    jsonl_file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    class DummyTokenizer:
        def __call__(self, texts, max_length=64, padding="max_length", truncation=True, return_tensors="pt"):
            n = len(texts)
            return {
                "input_ids": torch.ones((n, max_length), dtype=torch.long),
                "attention_mask": torch.ones((n, max_length), dtype=torch.long),
            }

    ds = IntentDistillationDataset(jsonl_file, tokenizer=DummyTokenizer(), max_length=16)
    assert len(ds) == 2
    item = ds[0]
    assert set(item.keys()) == {"input_ids", "attention_mask", "soft_labels", "hard_label"}
    assert item["input_ids"].shape == (16,) and item["input_ids"].dtype == torch.long
    assert item["attention_mask"].shape == (16,) and item["attention_mask"].dtype == torch.long
    assert item["soft_labels"].shape == (5,) and item["soft_labels"].dtype == torch.float32
    assert item["hard_label"].ndim == 0 and item["hard_label"].dtype == torch.long
