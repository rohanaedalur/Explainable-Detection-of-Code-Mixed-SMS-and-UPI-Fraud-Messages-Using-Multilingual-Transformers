import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .data import load_data
from .evaluate import evaluate, labels, tactic_labels
from .model import BACKBONES, Detector, FraudModel, decisions


def calibrate(logits, expected, recall_target):
    def nll(log_temperature):
        scaled = logits / np.exp(log_temperature)
        return np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(expected)), expected])

    fit = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    temperature = float(np.exp(fit.x))
    probabilities = softmax(logits / temperature, axis=1)
    risk = probabilities[:, 2]
    ordered_risk = np.unique(np.r_[0, risk, 1])
    candidates = np.r_[0, (ordered_risk[:-1] + ordered_risk[1:]) / 2]
    fraud = expected == 2
    eligible = [cut for cut in candidates if (risk[fraud] >= cut).mean() >= recall_target]
    return temperature, float(max(eligible))


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_data(args.data)
    source = args.checkpoint or BACKBONES[args.model]
    encoder = AutoModel.from_pretrained(source, add_pooling_layer=False)
    if args.layers is not None:
        encoder.requires_grad_(False)
        if args.layers:
            for layer in encoder.encoder.layer[-args.layers:]:
                layer.requires_grad_(True)
    detector = Detector(FraudModel(encoder).to(device), AutoTokenizer.from_pretrained(source), args.max_length)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in detector.model.parameters() if parameter.requires_grad], lr=args.lr)
    train = data["train"]
    target_status = torch.tensor(labels(train), device=device)
    target_tactics = torch.tensor(tactic_labels(train), dtype=torch.float32, device=device)
    positives = target_tactics.sum(dim=0)
    tactic_loss = nn.BCEWithLogitsLoss(pos_weight=((len(train) - positives) / positives.clamp(min=1)).clamp(1, 10))
    history = []
    for epoch in range(args.epochs):
        detector.model.train()
        if args.layers == 0:
            encoder.eval()
        losses = []
        for indices in torch.randperm(len(train)).split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            status, tactics = detector.model(**detector.batch([train[i]["text"] for i in indices.tolist()]))
            loss = nn.functional.cross_entropy(status, target_status[indices]) + 0.5 * tactic_loss(tactics, target_tactics[indices])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        print(f"Epoch {epoch + 1}/{args.epochs} mean loss {history[-1]:.4f}", flush=True)
    calibration = data["calibration"]
    logits, _ = detector.logits([row["text"] for row in calibration])
    detector.temperature, detector.threshold = calibrate(logits.numpy(), labels(calibration), args.recall_target)
    test = data["test"]
    status_logits, tactic_logits = detector.logits([row["text"] for row in test])
    probabilities = (status_logits / detector.temperature).softmax(dim=1).numpy()
    tactics = tactic_logits.sigmoid().numpy()
    result = evaluate(test, decisions(probabilities, detector.threshold), probabilities, tactics)
    uncalibrated_risk = status_logits.softmax(dim=1).numpy()[:, 2]
    result["overall"]["uncalibrated_fraud_brier"] = float(np.mean(
        (uncalibrated_risk - (labels(test) == 2)) ** 2))
    result["experiment"] = {
        "backbone": BACKBONES[args.model], "synthetic": not bool(args.data),
        "device": device, "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
        "encoder_layers_unfrozen": args.layers, "batch_size": args.batch_size,
        "max_length": args.max_length, "loss": history, "temperature": detector.temperature,
        "fraud_threshold": detector.threshold, "calibration_recall_target": args.recall_target,
        "split_sizes": {key: len(rows) for key, rows in data.items()},
        "models_weights_source": "local checkpoint" if args.checkpoint else "Hugging Face",
    }
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    detector.save(args.output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=BACKBONES, default="muril")
    parser.add_argument("--checkpoint", help="Optional local pretrained encoder directory")
    parser.add_argument("--data", help="Annotated CSV. Omit to use the synthetic benchmark")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--layers", type=int, help="Number of final encoder layers to tune, 0 freezes all. Omit for full fine-tuning")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recall-target", type=float, default=0.9)
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size, args.threads, args.max_length) <= 0 or args.lr <= 0
            or not 0 < args.recall_target <= 1 or (args.layers is not None and args.layers < 0)):
        parser.error("Invalid training settings")
    run(args)


if __name__ == "__main__":
    main()
