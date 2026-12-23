from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "alignment_rerun" / "sources"
OFFICIAL = ROOT / "official_classification_5_context"
sys.path.insert(0, str(ROOT))
from alignment_rerun.build_aligned_data import align_example, keyed
from audit_multicite import index_raw, load_json, normalize
from evaluate_all_official_test import sha256, write_once


def build():
    by_paper = index_raw(load_json(SOURCE / "full.json"))
    source_papers = {}
    for paper_id, papers in by_paper.items():
        source_papers[paper_id] = []
        for key, paper in papers:
            positions = defaultdict(list)
            sentences = [normalize(row["text"]) for row in paper["x"]]
            for i, sentence in enumerate(sentences):
                positions[sentence].append(i)
            source_papers[paper_id].append((key, paper, sentences, positions))

    aligned, audit = {}, {}
    for split in ("train", "dev"):
        one = keyed(load_json(SOURCE / f"one_{split}.json"))
        gold = keyed(load_json(SOURCE / f"gold_{split}.json"))
        five = keyed(load_json(OFFICIAL / f"{split}.json"))
        if one.keys() != gold.keys() or one.keys() != five.keys():
            raise ValueError(f"Official {split} IDs disagree across source representations")
        rows, exclusions = [], {}
        counts = Counter()
        for item_id, entry in one.items():
            labels = set(entry["y"].split())
            if labels != set(gold[item_id]["y"].split()) or labels != set(five[item_id]["y"].split()):
                raise ValueError(f"Official labels disagree for {item_id}")
            reason, row = align_example(entry, gold[item_id], five[item_id],
                                        source_papers.get(item_id.split("_")[0], ()))
            counts[reason] += 1
            if row is None:
                exclusions[item_id] = reason
                continue
            rows.append(row)

        aligned[split] = rows
        audit[split] = {
            "classification_examples": len(five),
            "aligned_examples": len(rows),
            "outcomes": dict(counts),
            "excluded_ids": exclusions,
            "with_offcitation_evidence": sum(
                any(gold for i, gold in enumerate(row["gold_mask"]) if i != row["center_slot"])
                for row in rows
            ),
            "gold_outside_window": sum(row["gold_outside_window"] > 0 for row in rows),
        }
        print(split, len(five), len(rows), dict(counts), flush=True)
    audit["source_sha256"] = {str(path.relative_to(ROOT)):sha256(path) for path in (
        *sorted(SOURCE.glob("*.json")), OFFICIAL/"train.json", OFFICIAL/"dev.json",
    )}
    return aligned, audit


def main():
    data, audit = build()
    for path, value in ((HERE / "aligned_examples.json", data), (HERE / "data_audit.json", audit)):
        if path.exists():
            if load_json(path) != value:
                raise ValueError(f"Existing generated file has different data: {path}")
        else:
            write_once(path, value)


if __name__ == "__main__":
    main()

