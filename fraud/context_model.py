"""Contextual XLM-R scoring from message tokens alone."""
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .embeddings import BACKBONE_REVISIONS
from .model import BACKBONES
from .public_data import CLASSES


class ContextDetector(nn.Module):
    def __init__(self, checkpoint=None):
        super().__init__()
        source = checkpoint or BACKBONES["xlmr"]
        revision = None if checkpoint else BACKBONE_REVISIONS["xlmr"]
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
        self.encoder = AutoModel.from_pretrained(source, revision=revision, add_pooling_layer=False)
        self.head = nn.Sequential(nn.LayerNorm(self.encoder.config.hidden_size), nn.Dropout(0.15),
                                  nn.Linear(self.encoder.config.hidden_size, len(CLASSES)))
        self.temperature = 1.0
        self.threshold = 0.5

    def forward(self, texts):
        tokens = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                                max_length=96).to(self.head[2].weight.device)
        hidden = self.encoder(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        return self.head((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1))

    @torch.inference_mode()
    def logits(self, texts):
        self.eval()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        scores = torch.empty(len(texts), len(CLASSES))
        for start in range(0, len(order), 32):
            indices = order[start:start + 32]
            scores[indices] = self([texts[i] for i in indices]).cpu()
        return scores.numpy()

    def predict(self, texts):
        from scipy.special import softmax

        return softmax(self.logits(texts) / self.temperature, axis=1)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"block": self.encoder.encoder.layer[-1].state_dict(), "head": self.head.state_dict()},
                   path / "weights.pt")
        (path / "settings.json").write_text(json.dumps(
            {"temperature": self.temperature, "threshold": self.threshold}), encoding="utf-8")

    @classmethod
    def load(cls, path, checkpoint=None):
        detector = cls(checkpoint)
        path = Path(path)
        artifact = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        detector.encoder.encoder.layer[-1].load_state_dict(artifact["block"])
        detector.head.load_state_dict(artifact["head"])
        settings = json.loads((path / "settings.json").read_text(encoding="utf-8"))
        detector.temperature = settings["temperature"]
        detector.threshold = settings["threshold"]
        return detector.eval()
