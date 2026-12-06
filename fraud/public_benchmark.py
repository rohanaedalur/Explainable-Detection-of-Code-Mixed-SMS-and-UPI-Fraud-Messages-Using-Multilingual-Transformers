"""Fit and compare real-corpus classifiers on fixed template-group splits."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             f1_score, log_loss, precision_recall_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

from .public_data import CLASSES
from .text import language_signals


def lexical_model():
    return make_pipeline(FeatureUnion([
        ("character", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
    ]), LogisticRegression(C=6, max_iter=1000, class_weight="balanced"))


def semantic_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.02, max_iter=1000, class_weight="balanced"))


def tune_temperature(logits, expected):
    return float(np.exp(minimize_scalar(
        lambda value: log_loss(expected, softmax(logits / np.exp(value), axis=1), labels=range(3)),
        bounds=(-2, 3), method="bounded").x))


def fit_threshold(probabilities, expected):
    precision, recall, thresholds = precision_recall_curve(expected == 2, probabilities[:, 2])
    scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    feasible = (precision[:-1] >= 0.85) & (recall[:-1] > 0)
    if feasible.any():
        scores = np.where(feasible, scores, -1)
    selected = np.flatnonzero(scores == scores.max())[-1]
    return float(thresholds[selected]), bool(feasible.any())


def predict_classes(probabilities, threshold):
    return np.where(probabilities[:, 2] >= threshold, 2, probabilities[:, :2].argmax(axis=1))


def groups_for(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["group"]].append(i)
    return groups


def nested_subset(rows, maximum, rng):
    """Approximate a message budget by taking complete class-stratified groups."""
    classes = defaultdict(list)
    for group in groups_for(rows).values():
        classes[rows[group[0]]["label"]].append(group)
    selected = []
    for groups in classes.values():
        count = sum(map(len, groups))
        target = round(maximum * count / len(rows))
        seen = 0
        for index in rng.permutation(len(groups)):
            if seen >= target:
                break
            selected.extend(groups[index])
            seen += len(groups[index])
    return np.array(sorted(selected))


def bootstrap(rows, labels, predictions, reference=None):
    groups = list(groups_for(rows).values())
    rng = np.random.default_rng(2026)
    values = []
    for _ in range(400):
        sample = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        options = {"average": "macro", "labels": range(3), "zero_division": 0}
        score = f1_score(labels[sample], predictions[sample], **options)
        if reference is not None:
            score -= f1_score(labels[sample], reference[sample], **options)
        values.append(score)
    return np.percentile(values, [2.5, 97.5]).tolist()


def evaluated(rows, expected, probabilities, threshold, intervals):
    predicted = predict_classes(probabilities, threshold)
    report = classification_report(expected, predicted, labels=range(3), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    reliability, forecast = calibration_curve(expected == 2, probabilities[:, 2], n_bins=10, strategy="quantile")
    result = {"accuracy": report["accuracy"], "macro_f1": report["macro avg"]["f1-score"],
              "classes": {label: report[label] for label in CLASSES}, "threshold": threshold,
              "smishing_average_precision": average_precision_score(expected == 2, probabilities[:, 2]),
              "smishing_brier": float(np.mean((probabilities[:, 2] - (expected == 2)) ** 2)),
              "reliability_curve": list(zip(forecast.tolist(), reliability.tolist())),
              "confusion_matrix": confusion_matrix(expected, predicted, labels=range(3)).tolist()}
    if intervals:
        result["group_bootstrap_macro_f1_95ci"] = bootstrap(rows, expected, predicted)
    return result


def transfer(rows, probabilities, threshold):
    hits = predict_classes(probabilities, threshold) == 2
    subsets = defaultdict(list)
    for i, row in enumerate(rows):
        subsets["all"].append(i)
        subsets[f'language/{row["language"]}'].append(i)
        subsets[f'subtype/{row["subtype"]}'].append(i)
        text = re.sub(r"\b(?:UPI_ID|PHONE_NUMBER|ACCOUNT_NUMBER|EMAIL_ADDRESS)\b", "", row["text"])
        signals = language_signals(text)
        if signals["code_mixed"]:
            subsets["heuristic_code_mixed"].append(i)
        if {"latin", "devanagari"} <= set(signals["scripts"]):
            subsets["script/latin_and_devanagari"].append(i)
        if re.search(r"\b(?:upi|bhim)\b|यूपीआई", row["text"], re.I):
            subsets["explicit_upi_or_bhim_mentions"].append(i)
    result = {}
    for name, indices in sorted(subsets.items()):
        groups = defaultdict(list)
        for i in indices:
            groups[rows[i]["group"]].append(hits[i])
        result[name] = {"messages": len(indices), "template_groups": len(groups),
                        "recall": float(hits[indices].mean()),
                        "template_weighted_recall": float(np.mean([np.mean(v) for v in groups.values()]))}
    return result


def fit_models(embeddings, texts, labels, train, cal):
    models = {"tfidf": (lexical_model(), texts)}
    models.update({name: (semantic_model(), values) for name, values in embeddings.items()})
    probabilities, fitted = {}, {}
    for name, (model, values) in models.items():
        model.fit(values[train], labels[train])
        logits = model.decision_function(values)
        temperature = tune_temperature(logits[cal], labels[cal])
        probabilities[name] = softmax(logits / temperature, axis=1)
        fitted[name] = {"head": model, "temperature": temperature}

    for name in embeddings:
        lexical, semantic = probabilities["tfidf"], probabilities[name]
        weight = min(np.linspace(0, 1, 21), key=lambda value:
                     log_loss(labels[cal], (1 - value) * lexical[cal] + value * semantic[cal], labels=range(3)))
        hybrid = f"hybrid_{name}"
        probabilities[hybrid] = (1 - weight) * lexical + weight * semantic
        fitted[hybrid] = {"lexical_weight": float(1 - weight), "semantic_weight": float(weight),
                          "backbone": name}
    return probabilities, fitted


def india_adaptation(rows, partitions, embeddings, labels, texts, original, fitted):
    """Compare zero-shot and adaptation on the same India-linked campaign holdout."""
    external = partitions["external"]
    groups = np.array([rows[i]["group"] for i in external])
    hindi = np.array([rows[i]["language"] == "Hindi" for i in external])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=117)
    folds = [external[held] for _, held in splitter.split(external, hindi, groups)]
    target = np.concatenate(folds[:2])
    target_cal = folds[2]
    target_train = folds[3:]
    train = np.concatenate([partitions["train"], *target_train])
    cal = np.concatenate([partitions["calibration"], target_cal])
    test = partitions["test"]
    adapted, fitted_adaptation = fit_models(embeddings, texts, labels, train, cal)
    result = {
        "training_messages": len(train), "extra_training_messages": sum(map(len, target_train)),
        "extra_calibration_messages": len(target_cal),
        "test_messages": len(target), "test_template_groups": len({rows[i]["group"] for i in target}),
        "models": {},
    }
    target_rows, main_rows = ([rows[i] for i in partition] for partition in (target, test))
    for name, probabilities in adapted.items():
        before = fitted[name]["threshold"]
        after, constraint_met = fit_threshold(probabilities[cal], labels[cal])
        fitted_adaptation[name]['threshold'] = after
        result["models"][name] = {
            "zero_shot_recall": transfer(target_rows, original[name][target], before),
            "adapted_recall": transfer(target_rows, probabilities[target], after),
            "adapted_mendeley": evaluated(main_rows, labels[test], probabilities[test], after, False),
            "calibration_precision_target_met": constraint_met,
        }
    return result, fitted_adaptation


def run(args):
    payload = args.data.read_bytes()
    rows = json.loads(payload)
    fingerprint = hashlib.sha256(payload).hexdigest()
    embeddings = {}
    for path in args.embedding:
        with np.load(path) as cached:
            if cached["dataset"].item() != fingerprint:
                raise ValueError("Embedding cache belongs to another dataset")
            values = cached["embeddings"]
            if values.ndim != 2 or len(values) != len(rows):
                raise ValueError("Embedding cache has an incompatible shape")
            embeddings[cached["model"].item()] = values

    partitions = {split: np.array([i for i, row in enumerate(rows) if row["split"] == split])
                  for split in ("train", "calibration", "test", "external")}
    labels = np.array([CLASSES.index(row["label"]) for row in rows])
    texts = np.array([row["text"] for row in rows])
    all_train, cal, test, external = (partitions[key] for key in partitions)
    test_rows, external_rows = ([rows[i] for i in partition] for partition in (test, external))
    reports = {}
    for budget in (600, 1800, len(all_train)):
        full = budget == len(all_train)
        train = all_train if full else all_train[nested_subset(
            [rows[i] for i in all_train], budget, np.random.default_rng(42))]
        probabilities, fitted = fit_models(embeddings, texts, labels, train, cal)

        lexical_threshold, _ = fit_threshold(probabilities["tfidf"][cal], labels[cal])
        reference = predict_classes(probabilities["tfidf"][test], lexical_threshold)
        metrics = {}
        for name, probs in probabilities.items():
            threshold, constraint_met = fit_threshold(probs[cal], labels[cal])
            fitted[name]["threshold"] = threshold
            metrics[name] = {"mendeley": evaluated(test_rows, labels[test], probs[test], threshold, full),
                             "calibration_precision_target_met": constraint_met}
            if name.startswith("hybrid"):
                metrics[name]["semantic_weight"] = fitted[name]["semantic_weight"]
            if full:
                metrics[name]["imc_india"] = transfer(external_rows, probs[external], threshold)
                if name != "tfidf":
                    metrics[name]["mendeley"]["macro_f1_delta_vs_tfidf_95ci"] = bootstrap(
                        test_rows, labels[test], predict_classes(probs[test], threshold), reference=reference)

        reports[str(budget)] = {"training_messages": len(train),
                                "training_classes": dict(Counter(rows[i]["label"] for i in train)),
                                "training_template_groups": len({rows[i]["group"] for i in train}),
                                "models": metrics}
        print(f"Completed {len(train)} training messages", flush=True)
    reports["india_adaptation"], adapted = india_adaptation(
        rows, partitions, embeddings, labels, texts, probabilities, fitted)
    if args.artifact:
        args.artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"main": fitted, "india": adapted}, args.artifact)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(reports, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--embedding", action="append", default=[], type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--artifact", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
