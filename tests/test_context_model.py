import numpy as np

from fraud.context_train import fit_cutoff, payment_cases
from fraud.public_benchmark import predict_classes


def test_cutoff_accounts_for_benign_payment_alerts():
    probabilities = np.array([[0.08, 0.02, 0.90], [0.13, 0.02, 0.85],
                              [0.38, 0.02, 0.60], [0.85, 0.05, 0.10]])
    labels = np.array([2, 2, 0, 0])
    payment = np.array([[0.25, 0.02, 0.73], [0.06, 0.04, 0.90]])
    cutoff = fit_cutoff(probabilities, labels, payment, np.array([0, 2]))
    assert np.array_equal(predict_classes(probabilities, cutoff), labels)
    assert predict_classes(payment, cutoff)[0] == 0


def test_payment_cases_include_both_labels_per_partition():
    rows = payment_cases()
    assert len({row["text"] for row in rows}) == len(rows)
    for split in ("train", "calibration", "test"):
        assert {row["label"] for row in rows if row["split"] == split} == {"ham", "smishing"}
    reported = [row for row in rows if "₹499" in row["text"]]
    assert len(reported) == 1 and reported[0]["split"] == "test"


def test_context_api_uses_text_only_profile(monkeypatch):
    from fastapi.testclient import TestClient
    from fraud.api import create_app
    from fraud.context_model import ContextDetector

    class Stub:
        threshold = 0.7

        def predict(self, texts):
            assert texts == ["UPI payment completed. View your bank statement."]
            return np.array([[0.90, 0.02, 0.08]])

    monkeypatch.setenv("FRAUD_CONTEXT_DIR", "test-checkpoint")
    monkeypatch.setattr(ContextDetector, "load", lambda path, checkpoint: Stub())
    with TestClient(create_app()) as client:
        response = client.post("/predict", json={
            "text": "UPI payment completed. View your bank statement.", "explain": False,
        })
    assert response.status_code == 200
    assert response.json()["classification"] == "ham"
    assert response.json()["fraud_risk"] == 0.08
    assert response.json()["security_signals"] == []
