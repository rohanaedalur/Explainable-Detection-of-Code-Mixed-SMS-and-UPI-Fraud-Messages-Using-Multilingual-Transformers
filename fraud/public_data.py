"""Build leakage-aware benchmarks from published SMS corpora."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .text import prepare

CLASSES = ("ham", "spam", "smishing")
SOURCES = {
    "mendeley.csv": (
        "https://raw.githubusercontent.com/nmbenton/INFO-4360-Project/28aecc2ed382f5905ef555d6b9edc0aa4891ab32/data/Dataset_5971.csv",
        "649844f1c62a6b27e145eaf17a65f7010c56c390e11a794ea8329993a05ba71e",
    ),
    "imc.csv": (
        "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/a6175560b57387199871e51fbef6bc523d2516b4/dataset/final_dataset_output.csv",
        "1bbd1e9e82c3ea023112207b80da268a5c4a07d2353c2b0898360ab037fa9a64",
    ),
}
SIMILARITY = 0.85


def fetch(folder, filename):
    url, digest = SOURCES[filename]
    path = folder / filename
    if not path.exists():
        with urlopen(url, timeout=90) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {filename}")
        path.write_bytes(payload)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {filename}")
    return path


def canonical(text):
    text = re.sub(r"\d+", "0", text.casefold())
    return " ".join(re.findall(r"\w+", text))


def group_templates(texts, similarity=SIMILARITY):
    """Merge exact canonical matches and connected near-duplicate pairs."""
    keys = list(dict.fromkeys(map(canonical, texts)))
    ids = {key: i for i, key in enumerate(keys)}
    parents = list(range(len(keys)))

    def root(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    long_ids = [i for i, key in enumerate(keys) if len(key) >= 24]
    if long_ids:
        vectors = TfidfVectorizer(analyzer="char", ngram_range=(4, 5), dtype=np.float32).fit_transform(
            [keys[i] for i in long_ids])
        for start in range(0, len(long_ids), 128):
            matches = (vectors[start:start + 128] @ vectors.T).tocoo()
            for a, b in zip(matches.row[matches.data >= similarity], matches.col[matches.data >= similarity]):
                i, j = long_ids[start + int(a)], long_ids[int(b)]
                if j < i and min(len(keys[i]), len(keys[j])) / max(len(keys[i]), len(keys[j])) >= 0.65:
                    left, right = sorted((root(i), root(j)))
                    parents[right] = left

    return [root(ids[canonical(text)]) for text in texts]


def rows_from(folder):
    with fetch(folder, "mendeley.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            label = row["LABEL"].strip().lower()
            if label in CLASSES and row["TEXT"].strip():
                yield {"source": "mendeley", "text": prepare(row["TEXT"]), "label": label,
                       "language": "", "subtype": ""}
    with fetch(folder, "imc.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            language = row["language"]
            if (row["original_network_country"] == "IND" or language == "Hindi") and (
                row["scam_type"] not in {"spam", ""} and row["text"].strip()
            ):
                yield {"source": "imc_india", "text": prepare(row["text"]), "label": "smishing",
                       "language": language, "subtype": row["scam_type"]}


def build(rows):
    texts = [row["text"] for row in rows]
    clusters = group_templates(texts)
    by_group = defaultdict(list)
    for row, group in zip(rows, clusters):
        by_group[group].append(dict(row, group=group))
    main, external, omitted = [], [], Counter()
    for members in by_group.values():
        local = [row for row in members if row["source"] == "mendeley"]
        distant = [row for row in members if row["source"] == "imc_india"]
        if len({row["label"] for row in local}) > 1:
            omitted["conflicting_main_rows"] += len(local)
            omitted["external_rows_in_conflicting_group"] += len(distant)
            continue
        if local:
            unique = {row["text"].casefold(): row for row in local}
            main.extend(unique.values())
            omitted["exact_main_duplicates"] += len(local) - len(unique)
            omitted["external_overlap_rows"] += len(distant)
        if distant and not local:
            unique = {(row["text"].casefold(), row["language"], row["subtype"]): row for row in distant}
            external.extend(unique.values())
            omitted["exact_external_duplicates"] += len(distant) - len(unique)

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    labels = [row["label"] for row in main]
    groups = [row["group"] for row in main]
    for fold, (_, held) in enumerate(splitter.split(np.zeros(len(main)), labels, groups)):
        split = {0: "test", 1: "calibration"}.get(fold, "train")
        for i in held:
            main[i]["split"] = split
    data = main + [dict(row, split="external") for row in external]
    split_groups = defaultdict(set)
    for row in data:
        split_groups[row["group"]].add(row["split"])
    if any(len(values) > 1 for values in split_groups.values()):
        raise RuntimeError("Template groups leaked across splits")
    return data, dict(omitted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    rows, omitted = build(list(rows_from(args.cache)))
    (args.cache / "benchmark.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    counts = {split: {"messages": len(subset), "template_groups": len({row["group"] for row in subset}),
                      "classes": dict(Counter(row["label"] for row in subset))}
              for split in ("train", "calibration", "test", "external")
              if (subset := [row for row in rows if row["split"] == split])}
    manifest = {"group_similarity": SIMILARITY, "omitted": omitted, "splits": counts}
    (args.cache / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
