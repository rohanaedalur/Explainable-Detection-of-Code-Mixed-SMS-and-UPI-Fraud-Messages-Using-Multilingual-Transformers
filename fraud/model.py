from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from .text import FEATURES, STATUS, TACTICS, security_features

BACKBONES = {"muril": "google/muril-base-cased", "xlmr": "FacebookAI/xlm-roberta-base"}


class FraudModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        size = encoder.config.hidden_size + len(FEATURES)
        self.dropout = nn.Dropout(0.15)
        self.status = nn.Linear(size, len(STATUS))
        self.tactics = nn.Linear(size, len(TACTICS))

    def forward(self, features, **tokens):
        pooled = self.encoder(**tokens).last_hidden_state[:, 0]
        fused = self.dropout(torch.cat((pooled, features), dim=1))
        return self.status(fused), self.tactics(fused)


@dataclass
class Detector:
    model: FraudModel
    tokenizer: object
    max_length: int = 128
    temperature: float = 1.0
    threshold: float = 0.5

    def batch(self, texts):
        tokens = self.tokenizer(texts, padding=True, truncation=True,
                                max_length=self.max_length, return_tensors="pt")
        features = torch.tensor([security_features(text) for text in texts], dtype=torch.float32)
        device = next(self.model.parameters()).device
        return {"features": features.to(device), **tokens.to(device)}

    @torch.inference_mode()
    def logits(self, texts):
        self.model.eval()
        batches = [self.model(**self.batch(texts[i:i + 32])) for i in range(0, len(texts), 32)]
        return tuple(torch.cat(parts).cpu() for parts in zip(*batches))

    def predict(self, texts):
        status, tactics = self.logits(list(texts))
        return (status / self.temperature).softmax(dim=-1).numpy(), tactics.sigmoid().numpy()

    @torch.inference_mode()
    def feature_effects(self, text, label, original_probability):
        present = [i for i, value in enumerate(security_features(text)) if value]
        if not present:
            return []
        self.model.eval()
        batch = self.batch([text] * len(present))
        batch["features"][range(len(present)), present] = 0
        logits, _ = self.model(**batch)
        scores = (logits / self.temperature).softmax(dim=-1)[:, label].tolist()
        return [{"signal": list(FEATURES)[i], "probability_delta": original_probability - score}
                for i, score in zip(present, scores)]

    def save(self, folder):
        import json
        from pathlib import Path

        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.model.encoder.config.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        torch.save(self.model.state_dict(), folder / "weights.pt")
        (folder / "settings.json").write_text(json.dumps({
            "temperature": self.temperature, "threshold": self.threshold,
            "max_length": self.max_length,
        }), encoding="utf-8")

    @classmethod
    def load(cls, folder):
        import json
        from pathlib import Path

        folder = Path(folder)
        config = AutoConfig.from_pretrained(folder, local_files_only=True)
        model = FraudModel(AutoModel.from_config(config, add_pooling_layer=False))
        model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True, map_location="cpu"))
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        return cls(model, tokenizer, **json.loads((folder / "settings.json").read_text()))


def decisions(probabilities, threshold):
    return np.where(probabilities[:, 2] >= threshold, 2, probabilities[:, :2].argmax(axis=1))
