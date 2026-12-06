import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from transformers import BertConfig, BertModel, BertTokenizerFast

from fraud.api import create_app
from fraud.data import load_data
from fraud.model import Detector, FraudModel, decisions
from fraud.predict import analyze
from fraud.text import language_signals, prepare, security_features
from fraud.train import calibrate


class EvidenceDetector:
    threshold = 0.6

    def feature_effects(self, _text, _label, _original_probability):
        return []

    def predict(self, texts):
        risks = np.array([0.8 if "OTP" in text else 0.15 for text in texts])
        return np.column_stack((0.9 - risks, np.full(len(texts), 0.1), risks)), np.full((len(texts), 8), 0.2)


def test_preserves_security_signals_while_masking_identifiers():
    raw = "ＵＰＩ  ₹9001  share OTP account no. 1234 5678 9901 +91 98765 43210 user@upi https://host.invalid/p?q=x"
    masked = prepare(raw)
    assert masked == "UPI ₹9001 share OTP account no. ACCOUNT_NUMBER PHONE_NUMBER UPI_ID https://external.invalid"
    assert security_features(masked) == [1, 0, 1, 0, 0, 1]


@pytest.mark.parametrize("text,script,romanized", [
    ("ನಿಮ್ಮ UPI payment", "kannada", False),
    ("உங்கள் UPI payment", "tamil", False),
    ("మీ UPI payment", "telugu", False),
    ("നിങ്ങളുടെ UPI payment", "malayalam", False),
    ("आपके UPI payment", "devanagari", False),
    ("Aapka UPI update karo", "latin", True),
])
def test_language_signals(text, script, romanized):
    result = language_signals(text)
    assert script in result["scripts"]
    assert result["romanized_indic"] == romanized and result["code_mixed"]


def test_campaign_and_exact_text_separation(tmp_path):
    data = load_data()
    groups = [{row["campaign"] for row in rows} for rows in data.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    path = tmp_path / "data.csv"
    rows = [dict(row, tactics=",".join(row["tactics"])) for rows in data.values() for row in rows]
    rows[-1]["campaign"] = rows[0]["campaign"]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="multiple splits"):
        load_data(path)


def test_calibration_threshold_uses_target_recall():
    logits = np.array([[3., 2., 0.], [1., 3., 0.], [0., 0., 3.], [2., 0., 1.]])
    expected = np.array([0, 1, 2, 2])
    temperature, threshold = calibrate(logits, expected, 1.)
    probabilities = torch.from_numpy(logits / temperature).softmax(1).numpy()
    assert temperature > 0
    assert (decisions(probabilities, threshold)[expected == 2] == 2).all()


def test_explanation_offsets_and_privacy():
    result = analyze(EvidenceDetector(), "Share OTP immediately with a person at 9876543210")
    assert result["classification"] == "fraudulent"
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-6
    assert "9876543210" not in str(result)
    assert result["evidence"]
    for span in result["evidence"]:
        assert result["masked_text"][span["start"]:span["end"]] == span["text"]


def test_http_contract_and_aggregate_feedback():
    with TestClient(create_app(EvidenceDetector(), "test-token")) as client:
        assert client.get("/health").json() == {"status": "ready"}
        result = client.post("/predict", json={"text": "Share OTP", "explain": False})
        assert result.status_code == 200 and result.json()["evidence"] == []
        assert client.post("/predict", json={"text": "   "}).status_code == 400
        invalid = client.post("/predict", json={"text": "confidential" * 100})
        assert invalid.status_code == 422 and "confidential" not in invalid.text
        review = {"predicted": "fraudulent", "reviewed": "suspicious"}
        assert client.post("/feedback", json=review).status_code == 401
        auth = {"Authorization": "Bearer test-token"}
        assert client.post("/feedback", json=review, headers=auth).status_code == 202
        assert client.get("/feedback", headers=auth).json() == [dict(review, count=1)]


def test_transformer_checkpoint_round_trip(tmp_path):
    torch.set_num_threads(2)
    vocabulary = tmp_path / "vocab.txt"
    vocabulary.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nshare\notp\n", encoding="utf-8")
    config = BertConfig(vocab_size=7, hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32)
    detector = Detector(FraudModel(BertModel(config, add_pooling_layer=False)),
                        BertTokenizerFast(vocab_file=str(vocabulary)), temperature=1.7, threshold=0.3)
    expected = detector.predict(["share OTP"])
    folder = tmp_path / "saved"
    detector.save(folder)
    restored = Detector.load(folder)
    assert restored.temperature == 1.7 and restored.threshold == 0.3
    for left, right in zip(expected, restored.predict(["share OTP"])):
        np.testing.assert_allclose(left, right)


@pytest.mark.parametrize("name", ["muril", "xlmr"])
def test_trained_checkpoint(name):
    path = Path("artifacts") / name
    if not (path / "settings.json").is_file():
        pytest.skip(f"Train {name} to run this checkpoint integration test")
    with TestClient(create_app(Detector.load(path))) as client:
        response = client.post("/predict", json={"text": "Aapka UPI payment successful. OTP share mat karein."})
        assert response.status_code == 200
        result = response.json()
        assert result["classification"] in result["probabilities"]
        assert abs(sum(result["probabilities"].values()) - 1) < 1e-6
        assert result["language"]["code_mixed"]
        assert "OTP" in result["masked_text"]
        assert {item["signal"] for item in result["feature_effects"]} == set(result["security_signals"])
