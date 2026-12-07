"""Load historical Indian financial-message hard negatives with upstream labels."""
import hashlib
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import xlrd

from .public_data import group_templates
from .text import prepare

BANKING_SOURCE = (
    "https://raw.githubusercontent.com/shshnk158/Multilingual-SMS-spam-detection-using-RNN/"
    "7d9fcdb9260c67e489a443ef0154a3bac936e489/Classification_Trails/On%20IndianDataset/revisedindiandataset.xls"
)
BANKING_SHA256 = "4048b8589a39589d40d3b5631a1e8a1f4807f9458a7ac331daeaebaec7ea604e"
FINANCIAL = re.compile(r"\b(?:upi|bhim|credited|debited|withdrawal|transaction|refund|a/c|purchase)\b", re.I)
PARTIAL_ID = re.compile(r"\b(?:[x*]{2,}\d{3,}|(?:txn|transaction|upi)\s+(?:ref(?:erence)?|id)(?:\s+no\.?)?\s*[:#]?\s*[A-Z0-9]{6,})\b", re.I)


def read_banking(path):
    path = Path(path)
    if not path.exists():
        with urlopen(BANKING_SOURCE, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != BANKING_SHA256:
            raise ValueError("Banking workbook checksum mismatch")
        path.write_bytes(payload)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != BANKING_SHA256:
        raise ValueError("Banking workbook checksum mismatch")
    sheet = xlrd.open_workbook(file_contents=payload).sheet_by_index(0)
    for index in range(1, sheet.nrows):
        _, label, text = sheet.row_values(index)
        if label in ("ham", "spam") and isinstance(text, str) and FINANCIAL.search(text):
            yield {"label": label, "text": prepare(PARTIAL_ID.sub("ACCOUNT_NUMBER", text))}


def banking_splits(rows, existing):
    groups = group_templates([row["text"] for row in existing + rows])
    existing_groups = set(groups[:len(existing)])
    accepted = {}
    conflicts = set()
    for row, group in zip(rows, groups[len(existing):]):
        if group not in existing_groups:
            variants = accepted.setdefault(group, {})
            variants[(row["text"].casefold(), row["label"])] = dict(row, group=group)
            if len({label for _, label in variants}) > 1:
                conflicts.add(group)
    clean = [row for group, variants in accepted.items() if group not in conflicts
             for row in variants.values()]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=81)
    folds = [indices for _, indices in splitter.split(
        clean, [row["label"] for row in clean], [row["group"] for row in clean])]
    return {name: [clean[i] for i in indices] for name, indices in
            (("test", folds[0]), ("calibration", folds[1]), ("train", np.concatenate(folds[2:])))}
