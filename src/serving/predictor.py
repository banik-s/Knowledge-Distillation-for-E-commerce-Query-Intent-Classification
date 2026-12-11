"""CPU inference wrapper for the distilled RoBERTa-base intent classifier."""

import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class IntentPredictor:
    """Loads the distilled student model once on CPU for low-latency inference."""

    def __init__(
        self,
        model_dir: str | Path = "artifacts/models/roberta_soft_kl",
        config_path: Optional[str | Path] = "configs/config.yaml",
        quantize_int8: bool = False,
        max_length: int = 64,
    ) -> None:
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        self.device = torch.device("cpu")
        self.max_length = max_length
        self.quantized = False

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(self.device)
        model.eval()

        if quantize_int8:
            try:
                model = torch.ao.quantization.quantize_dynamic(
                    model, {nn.Linear}, dtype=torch.qint8
                )
                self.quantized = True
            except Exception as exc:
                warnings.warn(f"Dynamic INT8 quantization failed, using FP32 model: {exc}")

        self.model = model

        if config_path and Path(config_path).exists():
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            self.labels: List[str] = list(cfg["labels"])
            self.max_length = int(cfg.get("student", {}).get("max_length", max_length))
        else:
            id2label = getattr(self.model.config, "id2label", {})
            self.labels = [id2label[i] for i in sorted(id2label.keys())]

    def warmup(self) -> None:
        """Run one dummy forward pass so startup caches and allocations settle."""
        self.predict("buy running shoes")

    def _format_probs(self, probs_row: torch.Tensor) -> Dict[str, Any]:
        probs_list = [round(float(x), 6) for x in probs_row.tolist()]
        top_idx = int(torch.argmax(probs_row).item())
        return {
            "intent": self.labels[top_idx],
            "confidence": probs_list[top_idx],
            "probabilities": {lbl: p for lbl, p in zip(self.labels, probs_list)},
        }

    @torch.inference_mode()
    def predict(self, query: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        encoded = self.tokenizer(
            query,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        logits = self.model(
            input_ids=encoded["input_ids"].to(self.device),
            attention_mask=encoded["attention_mask"].to(self.device),
        ).logits
        probs = F.softmax(logits[0], dim=-1)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        result = self._format_probs(probs)
        result["latency_ms"] = latency_ms
        return result

    @torch.inference_mode()
    def predict_batch(self, queries: List[str]) -> Tuple[List[Dict[str, Any]], float]:
        t0 = time.perf_counter()
        encoded = self.tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        logits = self.model(
            input_ids=encoded["input_ids"].to(self.device),
            attention_mask=encoded["attention_mask"].to(self.device),
        ).logits
        probs_batch = F.softmax(logits, dim=-1)
        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        per_item_latency = round(total_latency_ms / max(1, len(queries)), 2)

        predictions: List[Dict[str, Any]] = []
        for row in probs_batch:
            item = self._format_probs(row)
            item["latency_ms"] = per_item_latency
            predictions.append(item)
        return predictions, total_latency_ms
