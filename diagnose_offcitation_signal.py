"""Audit auxiliary signal coverage against the official MultiCite train/dev input.

Read-only source data. No model training or official test access.
"""

import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from official_joint_experiment import ExperimentConfig, LABELS, load_train_dev, normalize_citation


def normalized_text(value):
    return re.sub(r"\s+", " ", normalize_citation(value).replace("[CITE]", " ")).strip().lower()


def audit(rows):
    aligned = [row for row in rows if row["aux"] is not None]
    positive_examples = 0
    multilabel_positive_examples = 0
    gold_offcitation = 0
    gold_found_in_official = 0
    all_gold_found_examples = 0
    off_candidates = 0
    exact_windows = 0
    similarities = []
    label_total = Counter()
    label_positive = Counter()

    for row in aligned:
        aux = row["aux"]
        center = aux["center_slot"]
        official = normalized_text(row["text"])
        window = normalized_text(aux["fixed_window_marked"])
        exact_windows += official == window
        similarities.append(SequenceMatcher(None, official, window).ratio())
        gold_sentences = [
            normalized_text(sentence)
            for index, (sentence, gold) in enumerate(zip(aux["window"], aux["gold_mask"]))
            if index != center and gold
        ]
        off_candidates += len(aux["window"]) - 1
        for label in row["label"].split():
            label_total[label] += 1
            if gold_sentences:
                label_positive[label] += 1
        if gold_sentences:
            positive_examples += 1
            multilabel_positive_examples += len(row["label"].split()) > 1
            present = [sentence in official for sentence in gold_sentences]
            gold_offcitation += len(gold_sentences)
            gold_found_in_official += sum(present)
            all_gold_found_examples += all(present)

    similarities.sort()
    return {
        "official_examples": len(rows),
        "aligned_examples": len(aligned),
        "aligned_fraction": len(aligned) / len(rows),
        "examples_with_gold_offcitation": positive_examples,
        "multilabel_examples_with_gold_offcitation": multilabel_positive_examples,
        "offcitation_example_fraction_of_aligned": positive_examples / len(aligned),
        "gold_offcitation_sentences": gold_offcitation,
        "offcitation_candidates": off_candidates,
        "gold_offcitation_fraction_of_candidates": gold_offcitation / off_candidates,
        "gold_offcitation_sentences_found_verbatim_in_official_input": gold_found_in_official,
        "positive_examples_with_all_gold_found_in_official_input": all_gold_found_examples,
        "exact_official_aux_window_matches": exact_windows,
        "median_official_aux_window_similarity": similarities[len(similarities) // 2],
        "per_label": {
            label: {"aligned_examples": label_total[label],
                    "with_gold_offcitation": label_positive[label],
                    "fraction": label_positive[label] / label_total[label] if label_total[label] else None}
            for label in LABELS
        },
    }


def main():
    data = load_train_dev(ExperimentConfig())
    report = {split: audit(data[split]) for split in ("train", "dev")}
    path = Path("offcitation_signal_audit.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
