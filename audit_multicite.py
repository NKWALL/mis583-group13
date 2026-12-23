"""Audit MultiCite classification examples against full-text context labels.

This script uses only Python's standard library. It never reads the official test
split, so the development split remains the only source of validation examples.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import html
import json
from pathlib import Path
import random
import re


HASH_PATTERN = re.compile(r"([0-9a-f]{30})_")
HTML_TAG = re.compile(r"<[^>]+>")
WHITESPACE = re.compile(r"\s+")


def normalize(value: str | list[str]) -> str:
    if isinstance(value, list):
        value = " ".join(value)
    return WHITESPACE.sub(" ", html.unescape(HTML_TAG.sub("", value))).strip()


def load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def index_raw(raw: dict):
    by_hash = defaultdict(list)
    for key, paper in raw.items():
        match = HASH_PATTERN.search(key)
        if match:
            by_hash[match.group(1)].append((key, paper))
    return by_hash


def audit_split(name: str, one: list, gold: list, by_hash: dict):
    gold_by_id = {item["id"]: item for item in gold}
    if len(gold_by_id) != len(gold):
        raise ValueError(f"Duplicate IDs in {name} gold split")
    if {item["id"] for item in one} != set(gold_by_id):
        raise ValueError(f"One-sentence and gold IDs differ in {name}")

    counts = Counter()
    clean = []
    failures = []
    for item in one:
        counts["all"] += 1
        item_id = item["id"]
        if set(item["y"].split()) != set(gold_by_id[item_id]["y"].split()):
            counts["label_mismatch"] += 1
            failures.append((item_id, "label_mismatch"))
            continue

        citation_text = normalize(item["x"])
        paper_hash = item_id.split("_")[0]
        matches = [
            (key, paper, index)
            for key, paper in by_hash.get(paper_hash, [])
            for index, sentence in enumerate(paper["x"])
            if normalize(sentence["text"]) == citation_text
        ]
        if len(matches) != 1:
            counts["non_unique_citation_match"] += 1
            failures.append((item_id, f"citation_matches={len(matches)}"))
            continue
        counts["unique_citation_match"] += 1

        key, paper, center = matches[0]
        start = max(0, center - 2)
        stop = min(len(paper["x"]), center + 3)
        window = [normalize(paper["x"][i]["text"]) for i in range(start, stop)]
        gold_text = normalize(gold_by_id[item_id]["x"])
        mask = [bool(sentence) and sentence in gold_text for sentence in window]
        selected = " ".join(sentence for sentence, is_gold in zip(window, mask) if is_gold)
        if selected != gold_text:
            counts["gold_not_exactly_in_window"] += 1
            failures.append((item_id, "gold_not_exactly_in_window"))
            continue

        counts["clean"] += 1
        counts["multi_sentence_gold"] += sum(mask) > 1
        counts["citation_sentence_in_gold"] += mask[center - start]
        for label in item["y"].split():
            counts[f"label_{label}"] += 1
        citation_marked = " ".join(item["x"]) if isinstance(item["x"], list) else item["x"]
        marked_window = list(window)
        marked_window[center - start] = citation_marked
        clean.append(
            {
                "id": item_id,
                "paper_key": key,
                "label": item["y"],
                "center_slot": center - start,
                "citation_marked": citation_marked,
                "fixed_window_marked": " ".join(marked_window),
                "window": window,
                "gold_mask": mask,
                "gold_text": gold_text,
            }
        )
    return counts, clean, failures


def render_review_sample(rows: list[dict], seed: int) -> str:
    randomizer = random.Random(seed)
    samples = []
    for split, entries, single_n, multi_n in rows:
        single = [item for item in entries if sum(item["gold_mask"]) == 1]
        multi = [item for item in entries if sum(item["gold_mask"]) > 1]
        samples.extend((split, item) for item in randomizer.sample(single, single_n))
        samples.extend((split, item) for item in randomizer.sample(multi, multi_n))
    randomizer.shuffle(samples)

    lines = [
        "# MultiCite data-alignment review sample",
        "",
        "Deterministic 30-item sample: 20 train and 10 dev; half single-sentence and half multi-sentence gold contexts.",
        "The `GOLD` marker is derived from exact string reconstruction, not a model prediction.",
        "Review target: whether the cited sentence, neighboring sentences, and gold flags refer to the same citation instance.",
        "",
    ]
    for number, (split, item) in enumerate(samples, 1):
        lines.extend(
            [
                f"## {number}. {split} / {item['id']}",
                "",
                f"Labels: `{item['label']}`. Citation slot: {item['center_slot']}. Gold slots: "
                + ", ".join(str(i) for i, flag in enumerate(item["gold_mask"]) if flag),
                "",
            ]
        )
        for i, sentence in enumerate(item["window"]):
            tag = "GOLD" if item["gold_mask"][i] else "----"
            anchor = " CITE" if i == item["center_slot"] else ""
            lines.append(f"- `{i} {tag}{anchor}` {sentence}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--one-train", type=Path, required=True)
    parser.add_argument("--gold-train", type=Path, required=True)
    parser.add_argument("--one-dev", type=Path, required=True)
    parser.add_argument("--gold-dev", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()

    by_hash = index_raw(load_json(args.raw))
    train_counts, train_clean, train_failures = audit_split(
        "train", load_json(args.one_train), load_json(args.gold_train), by_hash
    )
    dev_counts, dev_clean, dev_failures = audit_split(
        "dev", load_json(args.one_dev), load_json(args.gold_dev), by_hash
    )
    train_papers = {item["paper_key"].split("_")[1] for item in train_clean}
    dev_papers = {item["paper_key"].split("_")[1] for item in dev_clean}
    if train_papers & dev_papers:
        raise ValueError("Paper-level train/dev leakage detected")

    args.output.mkdir(parents=True, exist_ok=True)
    clean_ids = {
        "train": [item["id"] for item in train_clean],
        "dev": [item["id"] for item in dev_clean],
    }
    (args.output / "clean_ids.json").write_text(
        json.dumps(clean_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output / "clean_examples.json").write_text(
        json.dumps({"train": train_clean, "dev": dev_clean}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (args.output / "audit_counts.json").write_text(
        json.dumps(
            {
                "train": dict(train_counts),
                "dev": dict(dev_counts),
                "excluded_train_examples": train_failures[:25],
                "excluded_dev_examples": dev_failures[:25],
                "paper_overlap": len(train_papers & dev_papers),
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    (args.output / "audit_sample.md").write_text(
        render_review_sample(
            [("train", train_clean, 10, 10), ("dev", dev_clean, 5, 5)], seed=20261102
        ),
        encoding="utf-8",
    )
    print("train", dict(train_counts))
    print("dev", dict(dev_counts))
    print("paper overlap", len(train_papers & dev_papers))
    print("Wrote clean_ids.json, clean_examples.json, audit_counts.json, audit_sample.md")


if __name__ == "__main__":
    main()
