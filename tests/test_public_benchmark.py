import numpy as np
import joblib

from fraud.public_benchmark import fit_threshold, lexical_model, nested_subset, predict_classes, tune_temperature
from fraud.public_data import CLASSES, build, group_templates
from fraud.public_predict import PublicDetector


def test_template_grouping_and_source_exclusion():
    texts = [
        "Please confirm your account at link after payment of Rs 1234 today",
        "Please confirm your account at link after payment of Rs 745 today",
        "Please confirm your account at a link after payment of Rs 745 today",
        "The train leaves from platform seven in the afternoon",
    ]
    groups = group_templates(texts)
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]

    rows = [{"source": "mendeley", "text": f"{label} {i}", "label": label, "language": "", "subtype": ""}
            for label in CLASSES for i in "ABCDEF"]
    rows.append(dict(rows[0], source="imc_india", label="smishing"))
    rows.append(dict(rows[0], source="imc_india", text="outside message", label="smishing"))
    data, dropped = build(rows)
    assert dropped["external_overlap_rows"] == 1
    assert sum(row["split"] == "external" for row in data) == 1
    memberships = {}
    for row in data:
        assert memberships.setdefault(row["group"], row["split"]) == row["split"]


def test_training_budgets_are_nested_and_keep_groups_whole():
    rows = [{"label": CLASSES[group % 3], "group": group} for group in range(10) for _ in range(3)]
    small = set(nested_subset(rows, 10, np.random.default_rng(42)))
    big = set(nested_subset(rows, 20, np.random.default_rng(42)))
    assert small < big
    assert all({i - i % 3 + j for j in range(3)} <= small for i in small)


def test_precision_target_is_applied_before_threshold_selection():
    probabilities = np.array([[0.05, 0.05, 0.9], [0.35, 0.05, 0.6],
                              [0.45, 0.05, 0.5], [0.45, 0.45, 0.1]])
    expected = np.array([2, 0, 2, 1])
    cutoff, feasible = fit_threshold(probabilities, expected)
    assert feasible and cutoff == 0.9
    assert list(predict_classes(probabilities, cutoff)).count(2) == 1


def test_public_detector_predicts_published_labels(tmp_path):
    texts = ["see you soon", "see you tomorrow", "discount now", "discount today",
             "verify password link", "verify password urgent link"]
    expected = np.repeat(np.arange(3), 2)
    head = lexical_model().fit(texts, expected)
    temperature = tune_temperature(head.decision_function(texts), expected)
    path = tmp_path / "head.joblib"
    joblib.dump({"main": {"tfidf": {"head": head, "temperature": temperature, "threshold": 0.5}}}, path)
    output = PublicDetector(path, "tfidf").analyze("verify password link", explain=True)
    assert output["classification"] == "smishing"
    assert set(output["probabilities"]) == set(CLASSES)
    assert output["tactics"] == []
    assert output["evidence"]
