"""PyTorch Dataset for e-commerce query intent distillation."""

import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset


class IntentDistillationDataset(Dataset):
    """Loads teacher soft-labeled JSONL records and tokenizes queries for RoBERTa."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: Any,
        max_length: int = 64,
        max_samples: int | None = None,
    ) -> None:
        self.records: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
                    if max_samples is not None and len(self.records) >= max_samples:
                        break

        if not self.records:
            raise ValueError(f"No records found in {jsonl_path}")

        queries = [rec["query"] for rec in self.records]
        encodings = tokenizer(
            queries,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        self.input_ids: torch.Tensor = encodings["input_ids"].long()
        self.attention_mask: torch.Tensor = encodings["attention_mask"].long()
        self.soft_labels: torch.Tensor = torch.tensor(
            [rec["probabilities"] for rec in self.records], dtype=torch.float32
        )
        self.hard_labels: torch.Tensor = torch.tensor(
            [rec["hard_label"] for rec in self.records], dtype=torch.long
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "soft_labels": self.soft_labels[idx],
            "hard_label": self.hard_labels[idx],
        }
