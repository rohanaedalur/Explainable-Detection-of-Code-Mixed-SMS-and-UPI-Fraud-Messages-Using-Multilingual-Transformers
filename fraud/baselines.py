import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from torch import nn

from .data import load_data
from .evaluate import evaluate, labels
from .text import security_features


def rules(text):
    link, urgency, credentials, payment, institution, _ = security_features(text)
    if credentials or (link and urgency):
        return 2
    if link or (payment and urgency) or (institution and urgency):
        return 1
    return 0


class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(257, 32)
        self.encoder = nn.LSTM(32, 48, batch_first=True, bidirectional=True)
        self.head = nn.Linear(96, 3)

    def forward(self, messages):
        sequences = [torch.tensor([byte + 1 for byte in message.encode("utf-8")[:384]]) for message in messages]
        padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(padded), [len(sequence) for sequence in sequences], batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.encoder(packed)
        return self.head(torch.cat((hidden[0], hidden[1]), dim=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    data = load_data(args.data)
    train, test = data["train"], data["test"]
    texts = [row["text"] for row in train]
    held_out = [row["text"] for row in test]
    targets = labels(train)
    classifier = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 5)), LinearSVC(random_state=42))
    classifier.fit(texts, targets)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    neural = BiLSTM()
    optimizer = torch.optim.Adam(neural.parameters(), lr=0.002)
    for _ in range(12):
        for indices in torch.randperm(len(train)).split(16):
            optimizer.zero_grad(set_to_none=True)
            logits = neural([texts[i] for i in indices.tolist()])
            nn.functional.cross_entropy(logits, torch.tensor(targets[indices])).backward()
            optimizer.step()
    with torch.inference_mode():
        neural_predictions = neural(held_out).argmax(dim=1).numpy()
    result = {"synthetic": not bool(args.data),
              "rules": evaluate(test, np.array([rules(text) for text in held_out])),
              "tfidf_svm": evaluate(test, classifier.predict(held_out)),
              "bilstm": evaluate(test, neural_predictions)}
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
