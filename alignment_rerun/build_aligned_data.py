"""Align official training/development rows to verified full-text sentence positions."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from audit_multicite import index_raw, load_json, normalize

CITE = re.compile(r"<cite>(.*?)</cite>", re.DOTALL)
SPAN = re.compile(r"<span\b[^>]*>(.*?)</span>", re.DOTALL)
INTENTS = {
    "@BACK@": "background", "@MOT@": "motivation", "@USE@": "uses",
    "@EXT@": "extends", "@SIM@": "similarities", "@DIF@": "differences",
    "@FUT@": "future_work",
}


def literal_markers(text, pattern):
    return tuple(normalize(match) for match in pattern.findall(text))


def unique_gold_path(gold, sentences, allowed, center):
    """Return up to two ordered full-sentence reconstructions including the anchor."""
    paths = {(0, False): [()]}
    for index in allowed:
        sentence = sentences[index]
        if not sentence:
            continue
        for (offset, seen_center), prefixes in tuple(
            (key, tuple(value)) for key, value in paths.items()
        ):
            fragment = (" " if offset else "") + sentence
            end = offset + len(fragment)
            if not gold.startswith(fragment, offset):
                continue
            if end < len(gold) and gold[end] != " ":
                continue
            destination = paths.setdefault((end, seen_center or index == center), [])
            destination.extend(prefix + (index,) for prefix in prefixes[:2 - len(destination)])
    return paths.get((len(gold), True), [])


def contains_official_window(paper, center, official_five):
    last = len(paper)
    for start in range(max(0, center - 5), center + 1):
        current = ""
        for end in range(start, min(last, start + 12)):
            current = f"{current} {paper[end]}".strip()
            if current == official_five and end >= center:
                return True
            if not official_five.startswith(current):
                break
    return False


def align_example(one, gold, five, candidate_papers):
    marked = one["x"] if isinstance(one["x"], list) else [one["x"]]
    nonempty = [sentence for sentence in marked if normalize(sentence)]
    if not nonempty:
        return "missing_citing_text", None
    if len(nonempty) != 1:
        return "multiple_citing_sentences", None
    if not candidate_papers:
        return "paper_not_in_full_release", None

    marked = nonempty[0]
    target = normalize(marked)
    markers = literal_markers(marked, CITE)
    if not markers:
        return "missing_target_marker", None
    intents = set(one["y"].split())
    gold_text = normalize(gold["x"])
    five_text = normalize(five["x"])
    candidates = []
    for paper_key, paper, sentences, positions_by_text in candidate_papers:
        for center in positions_by_text.get(target, ()):
            raw_sentence = paper["x"][center]
            sid = raw_sentence["sent_id"]
            anchored_contexts = [
                context
                for intent_id, info in paper["y"].items()
                if INTENTS.get(intent_id) in intents and sid in info["cite_sentences"]
                for context in info["gold_contexts"] if sid in context
            ]
            raw_markers = literal_markers(raw_sentence["text"], SPAN)
            exact_markers = markers == raw_markers
            if not anchored_contexts and not exact_markers:
                continue

            start, stop = max(0, center - 2), min(len(sentences), center + 3)
            window_range = range(start, stop)
            window_paths = unique_gold_path(gold_text, sentences, window_range, center)
            annotated_ids = {position for context in anchored_contexts for position in context}
            annotated_positions = [
                i for i, row in enumerate(paper["x"]) if row["sent_id"] in annotated_ids
            ]
            # For gold outside the training window, require anchored source annotations
            # as well as exact reconstruction of the official gold document excerpt.
            verified = unique_gold_path(gold_text, sentences, annotated_positions, center)
            if len(verified) == 1:
                gold_path = verified[0]
            elif len(window_paths) == 1:
                gold_path = window_paths[0]
            else:
                continue
            priority = (exact_markers, contains_official_window(sentences, center, five_text))
            candidates.append((priority, paper_key, paper, center, window_range, sentences, gold_path))

    if not candidates:
        if not any(target in positions for _, _, _, positions in candidate_papers):
            return "no_exact_citing_sentence", None
        return "gold_or_anchor_cannot_be_verified", None
    best_priority = max(candidate[0] for candidate in candidates)
    best = [candidate for candidate in candidates if candidate[0] == best_priority]
    if len(best) != 1:
        return "ambiguous_anchor", None

    _, key, paper, center, window_range, sentences, gold_path = best[0]
    window = [sentences[i] for i in window_range]
    mask = [i in gold_path for i in window_range]
    center_slot = center - window_range.start
    marked_window = window.copy()
    marked_window[center_slot] = marked
    return "aligned", {
        "id": one["id"], "paper_key": key, "label": one["y"], "center_slot": center_slot,
        "citation_marked": marked, "fixed_window_marked": " ".join(marked_window),
        "window": window, "gold_mask": mask, "gold_text": gold_text,
        "window_sentence_ids": [paper["x"][i]["sent_id"] for i in window_range],
        "gold_sentence_ids": [paper["x"][i]["sent_id"] for i in gold_path],
        "gold_outside_window": sum(i not in window_range for i in gold_path),
    }


def keyed(rows):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate classification instance ID")
    return result


def main():
    sources = HERE / "sources"
    raw_by_hash = index_raw(load_json(sources / "full.json"))
    indexed = {}
    for document_hash, papers in raw_by_hash.items():
        indexed[document_hash] = []
        for key, paper in papers:
            sentences = [normalize(row["text"]) for row in paper["x"]]
            positions = defaultdict(list)
            for index, sentence in enumerate(sentences):
                positions[sentence].append(index)
            indexed[document_hash].append((key, paper, sentences, positions))

    old = load_json(ROOT / "clean_examples.json")
    aligned, audit = {}, {}
    for split in ("train", "dev"):
        one = keyed(load_json(sources / f"one_{split}.json"))
        gold = keyed(load_json(sources / f"gold_{split}.json"))
        five = keyed(load_json(ROOT / "official_classification_5_context" / f"{split}.json"))
        if one.keys() != gold.keys() or one.keys() != five.keys():
            raise ValueError(f"IDs disagree across {split} representations")

        rows, excluded = [], {}
        counts = Counter()
        old_by_id = keyed(old[split])
        for id, entry in one.items():
            labels = set(entry["y"].split())
            if labels != set(gold[id]["y"].split()) or labels != set(five[id]["y"].split()):
                raise ValueError(f"Intent labels disagree for {id}")
            reason, row = align_example(entry, gold[id], five[id], indexed.get(id.split("_")[0], ()))
            counts[reason] += 1
            if row is None:
                excluded[id] = reason
                continue
            rows.append(row)

        new_by_id = keyed(rows)
        old_ids, new_ids = old_by_id.keys(), new_by_id.keys()
        common_ids = old_ids & new_ids
        changed = [
            id for id in sorted(common_ids)
            if any(old_by_id[id][key] != new_by_id[id][key] for key in ("center_slot", "window", "gold_mask", "citation_marked"))
        ]
        audit[split] = {
            "classification_examples": len(one),
            "outcomes": dict(counts),
            "recovered_ids": sorted(new_ids - old_ids),
            "dropped_old_ids": sorted(old_ids - new_ids),
            "changed_retained_ids": changed,
            "gold_outside_window": sum(row["gold_outside_window"] > 0 for row in rows),
            "offcitation_positives": sum(sum(row["gold_mask"]) - 1 for row in rows),
            "offcitation_candidates": sum(len(row["window"]) - 1 for row in rows),
            "excluded_ids": excluded,
        }
        aligned[split] = rows
        print(
            f"{split}: official={len(one)}, aligned={len(rows)}, "
            f"recovered={len(new_ids - old_ids)}, dropped={len(old_ids - new_ids)}, altered={len(changed)}, "
            f"outside_window={audit[split]['gold_outside_window']}; {dict(counts)}",
            flush=True,
        )

    pidgin = next(row for row in aligned["dev"] if row["id"] == "7c2586a172dc6f061817c3a8b3ebf0_2")
    assert pidgin["gold_mask"] == [False, False, True, True, False]
    for name, payload in (("aligned_examples.json", aligned), ("alignment_audit.json", audit)):
        path = HERE / name
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(path)


if __name__ == "__main__":
    main()
