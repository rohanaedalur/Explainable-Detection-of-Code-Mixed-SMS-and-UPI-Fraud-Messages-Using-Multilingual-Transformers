import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from .text import STATUS, TACTICS, language_signals


def labels(rows):
    return np.array([STATUS.index(row["label"]) for row in rows])


def tactic_labels(rows):
    return np.array([[tactic in row["tactics"] for tactic in TACTICS] for row in rows])


def metrics(rows, predicted, probabilities=None, tactics=None):
    expected = labels(rows)
    result = {"messages": len(rows), "campaigns": len({row["campaign"] for row in rows}),
              "accuracy": accuracy_score(expected, predicted),
              "macro_f1": f1_score(expected, predicted, labels=range(3), average="macro", zero_division=0),
              "fraud_precision": precision_score(expected == 2, predicted == 2, zero_division=0),
              "fraud_recall": recall_score(expected == 2, predicted == 2, zero_division=0),
              "confusion_matrix": confusion_matrix(expected, predicted, labels=range(3)).tolist()}
    if probabilities is not None:
        risk = probabilities[:, 2]
        result["fraud_brier"] = float(np.mean((risk - (expected == 2)) ** 2))
        bins = np.minimum((risk * 10).astype(int), 9)
        result["fraud_ece_10_bins"] = float(sum(
            mask.mean() * abs(risk[mask].mean() - (expected[mask] == 2).mean())
            for i in range(10) if (mask := bins == i).any()))
    if tactics is not None:
        result["tactic_micro_f1"] = f1_score(tactic_labels(rows),
                                             (tactics >= 0.5) & (predicted[:, None] != 0),
                                             average="micro", zero_division=0)
    return result


def evaluate(rows, predicted, probabilities=None, tactics=None):
    def summarize(indices):
        return metrics([rows[i] for i in indices], predicted[indices],
                       None if probabilities is None else probabilities[indices],
                       None if tactics is None else tactics[indices])

    groups = {}
    for i, row in enumerate(rows):
        signals = language_signals(row["text"])
        script = "+".join(signals["scripts"]) or "unknown"
        mix = "mixed" if signals["code_mixed"] else "no_mixing_detected"
        for family, key in (("language", row["language"]), ("script", script), ("code_mixing", mix)):
            groups.setdefault(family, {}).setdefault(key, []).append(i)
    return {"overall": summarize(list(range(len(rows)))),
            **{family: {key: summarize(indices) for key, indices in sorted(buckets.items())}
               for family, buckets in groups.items()}}
