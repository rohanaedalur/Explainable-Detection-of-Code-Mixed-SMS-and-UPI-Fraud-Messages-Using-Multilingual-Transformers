import numpy as np
from lime.lime_text import LimeTextExplainer

from .model import decisions
from .text import FEATURES, STATUS, TACTICS, language_signals, prepare, security_features

ADVICE = {
    "legitimate": "For unexpected activity, confirm the transaction in your official app.",
    "suspicious": "Pause and verify the request independently in your official bank or UPI app.",
    "fraudulent": "Avoid links and payment approvals in this message. Verify through your official bank or UPI app.",
}


def word_evidence(text, index, classes, predict_probabilities):
    spans = []
    if len(text.split()) >= 2:
        lime = LimeTextExplainer(class_names=list(classes), split_expression=r"\s+",
                                 bow=False, random_state=42)
        explanation = lime.explain_instance(text, predict_probabilities,
                                            labels=(index,), num_features=8, num_samples=64)
        words = explanation.domain_mapper.indexed_string
        for feature, weight in explanation.local_exp[index]:
            if weight > 0:
                start = int(words.string_position(feature)[0])
                word = words.word(feature)
                spans.append({"text": word, "start": start, "end": start + len(word), "weight": float(weight)})
    return spans


def analyze(detector, raw, explain=True):
    text = prepare(raw)
    if not text:
        raise ValueError("Enter a message with at least one non-whitespace character")
    status, tactic_probabilities = detector.predict([text])
    index = int(decisions(status, detector.threshold)[0])
    label = STATUS[index]
    tactics = sorted(((name, float(score)) for name, score in zip(TACTICS, tactic_probabilities[0])
                      if score >= 0.5 and index != 0), key=lambda item: -item[1])
    spans = word_evidence(text, index, STATUS, lambda batch: detector.predict(batch)[0]) if explain else []
    effects = detector.feature_effects(text, index, float(status[0, index])) if explain else []
    cues = [name for name, present in zip(FEATURES, security_features(text)) if present]
    message = f"The model assigned the {label} label."
    if spans:
        message = f"These words supported the model’s {label} prediction when tested by removing parts of the message."
    return {"classification": label, "fraud_risk": float(status[0, 2]),
            "probabilities": dict(zip(STATUS, status[0].astype(float).tolist())),
            "fraud_threshold": detector.threshold,
            "tactics": [{"category": name, "score": score} for name, score in tactics],
            "language": language_signals(text), "security_signals": cues, "evidence": spans,
            "feature_effects": effects, "masked_text": text, "reason": message, "advice": ADVICE[label]}
