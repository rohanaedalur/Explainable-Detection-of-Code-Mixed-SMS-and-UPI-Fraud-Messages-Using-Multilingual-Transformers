"""Represent public-corpus SMS using a frozen multilingual encoder."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from .model import BACKBONES
from .text import security_features

MAX_TOKENS = 64
BACKBONE_REVISIONS = {
    "muril": "afd9f36c7923d54e97903922ff1b260d091d202f",
    "xlmr": "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089",
}


class MessageEncoder:
    def __init__(self, model, checkpoint=None):
        source = checkpoint or BACKBONES[model]
        revision = None if checkpoint else BACKBONE_REVISIONS[model]
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = AutoModel.from_pretrained(source, revision=revision, add_pooling_layer=False).eval().to(self.device)

    @torch.inference_mode()
    def transform(self, texts, batch_size=48, progress=False):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        features = None
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = [texts[i] for i in indices]
            tokens = self.tokenizer(batch, return_tensors="pt", padding=True,
                                    max_length=MAX_TOKENS, truncation=True).to(self.device)
            hidden = self.encoder(**tokens).last_hidden_state
            mask = tokens.attention_mask.unsqueeze(-1)
            pooled = normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1))
            lexical = np.asarray([security_features(text) for text in batch], np.float32)
            values = np.hstack([pooled.cpu().numpy(), lexical])
            if features is None:
                features = np.empty((len(texts), values.shape[1]), dtype=np.float32)
            features[indices] = values
            if progress and start % (batch_size * 20) == 0:
                print(f"Encoded {start + len(batch)}/{len(texts)}", flush=True)
        return features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=BACKBONES, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    raw = args.data.read_bytes()
    data = json.loads(raw)
    encoder = MessageEncoder(args.model, args.checkpoint)
    features = encoder.transform([row["text"] for row in data], progress=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".npz", delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        np.savez(staging, embeddings=features, dataset=hashlib.sha256(raw).hexdigest(), model=args.model)
        staging.replace(args.output)
    finally:
        staging.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
