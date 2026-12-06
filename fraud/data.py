import csv
from pathlib import Path
from .text import STATUS, TACTICS, prepare

SPLITS = ("train", "calibration", "test")
DEMO = Path(__file__).resolve().parents[1] / "data" / "templates.txt"


def load_data(path=None):
    if path:
        with open(path, newline="", encoding="utf-8-sig") as source:
            rows = list(csv.DictReader(source))
    else:
        rows = []
        for number, line in enumerate(DEMO.read_text(encoding="utf-8").splitlines(), 1):
            if not line or line.startswith("#"):
                continue
            split, label, tactics, language, template = line.split("|", 4)
            # Amount variants stay together and exact repeats add no new evidence.
            amounts = ("149", "2750", "68000") if "{amount}" in template else ("149",)
            for amount in amounts:
                rows.append(dict(split=split, label=label, tactics=tactics, language=language,
                                 campaign=f"demo-{number}", text=template.format(amount=amount)))
    splits = {split: [] for split in SPLITS}
    campaigns, normalized = {}, {}
    for row in rows:
        split, label, campaign = row["split"], row["label"], row["campaign"].strip()
        tactics = tuple(value.strip() for value in row["tactics"].split(",") if value.strip())
        text = prepare(row["text"])
        if (split not in SPLITS or label not in STATUS or not campaign or not text
                or not row["language"].strip() or set(tactics) - set(TACTICS)
                or bool(tactics) == (label == "legitimate")):
            raise ValueError("Invalid split, class, tactic, campaign, language or text")
        if campaigns.setdefault(campaign, split) != split or normalized.setdefault(text.casefold(), split) != split:
            raise ValueError("A campaign or normalized message appears in multiple splits")
        splits[split].append(dict(row, campaign=campaign, tactics=tactics, text=text))
    if any({row["label"] for row in items} != set(STATUS) for items in splits.values()):
        raise ValueError("Every split must contain all three status labels")
    return splits
