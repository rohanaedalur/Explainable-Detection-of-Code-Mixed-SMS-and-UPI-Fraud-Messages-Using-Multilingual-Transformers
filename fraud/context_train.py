"""Fine-tune XLM-R on public SMS and payment-context contrast examples."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn

from .banking_data import banking_splits, read_banking
from .context_model import ContextDetector
from .public_benchmark import evaluated, nested_subset, predict_classes, transfer, tune_temperature
from .public_data import CLASSES
from .text import prepare

PAYMENT_CASES = Path(__file__).resolve().parents[1] / "data" / "payment_context.tsv"


def payment_cases():
    with PAYMENT_CASES.open(encoding="utf-8", newline="") as source:
        return [dict(row, text=prepare(row["text"])) for row in csv.DictReader(source, delimiter="\t")]


def partition(rows):
    main = {part: [row for row in rows if row["split"] == part] for part in ("train", "calibration", "test")}
    external = [row for row in rows if row["split"] == "external"]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=117)
    folds = [held for _, held in splitter.split(external, [r["language"] == "Hindi" for r in external],
                                                [r["group"] for r in external])]
    india_train = [external[i] for i in np.concatenate(folds[3:])]
    india_test = [external[i] for i in np.concatenate(folds[:2])]
    return main, india_train, india_test


def expected(rows):
    return np.array([CLASSES.index(row["label"]) for row in rows])


def sample_groups(rows, size, seed):
    indices = nested_subset(rows, size, np.random.default_rng(seed))
    return [rows[i] for i in indices]


def batches(rows, rng, size=16):
    order = rng.permutation(len(rows))
    for start in range(0, len(order), size * 12):
        bucket = sorted(order[start:start + size * 12], key=lambda i: len(rows[i]["text"]))
        chunks = [bucket[i:i + size] for i in range(0, len(bucket), size)]
        for index in rng.permutation(len(chunks)):
            yield [rows[i] for i in chunks[index]]


def fit_cutoff(probs, labels, payment_probs, payment_labels):
    risk = probs[:, 2]
    payment_risk = payment_probs[:, 2]
    negative, positive = labels != 2, labels == 2
    candidates = np.unique(np.r_[risk, payment_risk, 1.0])
    feasible = [cut for cut in candidates if (risk[negative] >= cut).mean() <= 0.01
                and not (payment_risk[payment_labels != 2] >= cut).any()]
    if not feasible:
        return 1.0
    def objective(cut):
        called = risk >= cut
        tp = (called & positive).sum()
        f1 = 2 * tp / (called.sum() + positive.sum())
        return f1, (payment_risk[payment_labels == 2] >= cut).mean(), cut
    return float(max(feasible, key=objective))


def case_results(rows, detector, probabilities):
    predicted = predict_classes(probabilities, detector.threshold)
    return [{"expected": row["label"], "predicted": CLASSES[i], "smishing": float(probs[2])}
            for row, i, probs in zip(rows, predicted, probabilities)]


def banking_results(rows, detector):
    probabilities = detector.predict([r["text"] for r in rows])
    labels = expected(rows)
    predicted = predict_classes(probabilities, detector.threshold)
    return {"messages": len(rows), "template_groups": len({r["group"] for r in rows}),
            "ham_messages": int((labels == 0).sum()), "ham_false_smishing": int(((labels == 0) & (predicted == 2)).sum()),
            "spam_messages": int((labels == 1).sum()), "spam_false_smishing": int(((labels == 1) & (predicted == 2)).sum())}


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    rows = json.loads(args.data.read_text(encoding="utf-8"))
    main, india_train, india_test = partition(rows)
    banking = banking_splits(list(read_banking(args.banking_file or args.data.parent / "indian.xls")), rows)
    print("Real banking split sizes", {split: len(values) for split, values in banking.items()}, flush=True)
    payment = {name: [row for row in payment_cases() if row["split"] == name]
               for name in ("train", "calibration", "test")}
    main_sample = sample_groups(main["train"], args.train_messages, 42)
    india_sample = sample_groups(india_train, args.india_messages, 117)
    # Revisit the authored contrasts with both labels represented evenly.
    training = main_sample + india_sample + banking["train"] + payment["train"] * 4
    detector = ContextDetector(args.checkpoint).to("cuda" if torch.cuda.is_available() else "cpu")
    detector.encoder.requires_grad_(False)
    detector.encoder.encoder.layer[-1].requires_grad_(True)
    optimizer = torch.optim.AdamW([
        {"params": detector.encoder.encoder.layer[-1].parameters(), "lr": 7e-5},
        {"params": detector.head.parameters(), "lr": 4e-4},
    ])
    device = next(detector.parameters()).device
    frequencies = np.bincount(expected(training), minlength=len(CLASSES))
    weights = torch.tensor(np.sqrt(frequencies.max() / frequencies), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    for epoch in range(args.epochs):
        detector.train()
        detector.encoder.eval()
        detector.encoder.encoder.layer[-1].train()
        losses = []
        for step, batch in enumerate(batches(training, rng), 1):
            optimizer.zero_grad(set_to_none=True)
            output = detector([row["text"] for row in batch])
            loss = criterion(output, torch.from_numpy(expected(batch)).to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(detector.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step % 25 == 0:
                print(f"Epoch {epoch + 1}, batch {step}: loss {np.mean(losses):.4f}", flush=True)
        print(f"Epoch {epoch + 1}: loss {np.mean(losses):.4f}", flush=True)

    calibration = main["calibration"] + banking["calibration"]
    logits = detector.logits([row["text"] for row in calibration])
    detector.temperature = tune_temperature(logits, expected(calibration))
    payment_cal = payment["calibration"]
    detector.threshold = fit_cutoff(softmax(logits / detector.temperature, axis=1), expected(calibration),
                                    detector.predict([r["text"] for r in payment_cal]), expected(payment_cal))
    detector.save(args.output)
    print(f"Calibrated cutoff {detector.threshold:.4f}. Evaluating held-out messages.", flush=True)
    test = main["test"]
    bank_test = banking["test"]
    result = {
        "training": {"main": len(main_sample), "india": len(india_sample),
                     "banking": len(banking["train"]), "authored_distinct": len(payment["train"]),
                     "authored_repetitions": 4, "epochs": args.epochs},
        "temperature": detector.temperature, "threshold": detector.threshold,
        "mendeley": evaluated(test, expected(test), detector.predict([r["text"] for r in test]),
                              detector.threshold, True),
        "india": transfer(india_test, detector.predict([r["text"] for r in india_test]), detector.threshold),
        "banking": banking_results(bank_test, detector),
        "payment_regressions": case_results(payment["test"], detector,
                                             detector.predict([r["text"] for r in payment["test"]])),
    }
    if args.baseline:
        from .public_predict import PublicDetector

        baseline = PublicDetector(args.baseline, "hybrid_xlmr", args.checkpoint, "india")
        result["baseline_banking"] = banking_results(bank_test, baseline)
        result["baseline_payment_regressions"] = case_results(
            payment["test"], baseline, baseline.predict([r["text"] for r in payment["test"]]))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--banking-file", type=Path)
    parser.add_argument("--baseline")
    parser.add_argument("--train-messages", type=int, default=900)
    parser.add_argument("--india-messages", type=int, default=220)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
