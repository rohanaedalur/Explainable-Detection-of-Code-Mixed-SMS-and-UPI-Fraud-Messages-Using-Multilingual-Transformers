import re
import unicodedata

STATUS = ("legitimate", "suspicious", "fraudulent")
TACTICS = ("phishing_link", "fake_kyc", "cashback_refund", "impersonation",
           "collect_request", "investment", "job_scam", "other")
FEATURES = {
    "external link": r"https?://[^\s]+|\bwww\.[^\s]+",
    "urgency": r"\b(?:urgent\w*|immediately|today|abhi|turant|jaldi|block\w*|expire\w*)\b|तुरंत|ಈಗಲೇ|உடனே|వెంటనే|ഉടൻ",
    "credential request": r"\b(?:share|send|enter|provide|batao|bhejo)\s+(?:your\s+)?(?:OTP|PIN|password)\b|\b(?:OTP|PIN)\s+(?:bhejo|batao|share)\b",
    "payment instruction": r"\b(?:scan|approve|collect request|pay|transfer|refund|cashback)\b",
    "institution claim": r"\b(?:bank|support|customer care|government|NPCI|KYC)\b",
    "identifier": r"\b(?:UPI_ID|PHONE_NUMBER|ACCOUNT_NUMBER|EMAIL_ADDRESS)\b",
}
PATTERNS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in FEATURES.items()}
URL = PATTERNS["external link"]
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
UPI = re.compile(r"\b[\w.+-]+@[\w-]+\b")
ACCOUNT = re.compile(r"\b(account(?:\s+(?:no\.?|number))?|a/c)(\s*[:#-]?\s*)(\d(?:[ -]?\d){3,})\b", re.I)
PHONE = re.compile(r"(?<!\w)(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\w)")
LONG_NUMBER = re.compile(r"(?<![\w₹])\d{9,}(?!\w)")
SCRIPTS = {"devanagari": (0x0900, 0x097f), "kannada": (0x0c80, 0x0cff),
           "tamil": (0x0b80, 0x0bff), "telugu": (0x0c00, 0x0c7f),
           "malayalam": (0x0d00, 0x0d7f)}
ROMANIZED = re.compile(r"\b(?:aapka|aapke|karo|karein|jayega|hai|bhejo|beku|maadi|nimma|pannunga|ungal|cheyandi|mee|cheyyuka|ningalude|nahi|mat|leni|chahiye)\b", re.I)
ENGLISH = re.compile(r"\b(?:your|please|payment|sent|received|bank|the|is|scan|account|UPI|refund|cashback|OTP|KYC|update|approve|link)\b", re.I)


def prepare(text):
    """Return normalized text with common sensitive values replaced by type."""
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    text = URL.sub("https://external.invalid", text)
    text = EMAIL.sub("EMAIL_ADDRESS", text)
    text = UPI.sub("UPI_ID", text)
    text = ACCOUNT.sub(r"\1 ACCOUNT_NUMBER", text)
    text = PHONE.sub("PHONE_NUMBER", text)
    return LONG_NUMBER.sub("ACCOUNT_NUMBER", text)


def security_features(text):
    return [float(bool(pattern.search(text))) for pattern in PATTERNS.values()]


def language_signals(text):
    text = URL.sub("", text)
    scripts = [name for name, (low, high) in SCRIPTS.items()
               if any(low <= ord(char) <= high and char.isalpha() for char in text)]
    latin = bool(re.search("[A-Za-z]", text))
    romanized = bool(ROMANIZED.search(text))
    english = bool(ENGLISH.search(text))
    return {"scripts": (["latin"] if latin else []) + scripts,
            "romanized_indic": romanized,
            "code_mixed": len(scripts) > 1 or bool(scripts and latin) or (romanized and english)}
