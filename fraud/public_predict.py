"""Inference for the public benchmark's published ham, spam and smishing labels."""

import os

import joblib
from scipy.special import softmax

from .embeddings import MessageEncoder
from .predict import word_evidence
from .public_benchmark import predict_classes
from .public_data import CLASSES
from .text import FEATURES, language_signals, prepare, security_features

ADVICE = {
    "ham": "For unexpected activity, check the transaction in the official app.",
    "spam": "Treat unsolicited requests cautiously. Verify the sender through a trusted channel.",
    "smishing": "Avoid message links and approval requests. Verify independently in the official app.",
}


class PublicDetector:
    def __init__(self, artifact, name, checkpoint=None, variant="main"):
        fitted = joblib.load(artifact)[variant]
        self.profile = fitted[name]
        self.threshold = self.profile["threshold"]
        self.lexical = fitted["tfidf"]
        backbone = self.profile.get("backbone", name)
        needs_encoder = name != "tfidf" and self.profile.get("semantic_weight", 1) > 0
        self.semantic = fitted[backbone] if needs_encoder else None
        self.encoder = MessageEncoder(backbone, checkpoint) if needs_encoder else None

    @staticmethod
    def probabilities(profile, values):
        logits = profile["head"].decision_function(values)
        return softmax(logits / profile["temperature"], axis=1)

    def predict(self, texts):
        weight = self.profile.get("semantic_weight")
        if self.encoder is None:
            return self.probabilities(self.lexical, texts)
        semantic = self.probabilities(self.semantic, self.encoder.transform(texts))
        if weight is None:
            return semantic
        return weight * semantic + (1 - weight) * self.probabilities(self.lexical, texts)

    def analyze(self, raw, explain=True):
        return analyze_public(raw, explain, self.predict, self.threshold)


def analyze_public(raw, explain, predict, threshold, include_signals=True):
    text = prepare(raw)
    if not text:
        raise ValueError("Enter a message with at least one non-whitespace character")
    probabilities = predict([text])
    index = int(predict_classes(probabilities, threshold)[0])
    label = CLASSES[index]
    spans = word_evidence(text, index, CLASSES, predict) if explain else []
    reason = (f"These words supported the {label} label in the local explanation."
              if spans else f"The model assigned the {label} label.")
    signals = [name for name, present in zip(FEATURES, security_features(text)) if present] if include_signals else []
    return {"classification": label, "fraud_risk": float(probabilities[0, 2]),
            "probabilities": dict(zip(CLASSES, probabilities[0].tolist())), "fraud_threshold": threshold,
            "risk_label": "Estimated smishing probability", "tactics": [], "feature_effects": [],
            "language": language_signals(text),
            "security_signals": signals,
            "evidence": spans, "masked_text": text, "reason": reason, "advice": ADVICE[label]}


def load_public_analyzer(artifact):
    detector = PublicDetector(artifact, os.getenv("FRAUD_PUBLIC_PROFILE", "hybrid_xlmr"),
                              os.getenv("FRAUD_PUBLIC_CHECKPOINT"), os.getenv("FRAUD_PUBLIC_VARIANT", "main"))
    return detector.analyze
