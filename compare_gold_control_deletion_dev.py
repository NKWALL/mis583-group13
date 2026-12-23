"""Compare removing gold versus similar-length non-gold sentences on dev.

Uses saved A/C checkpoints; never retrains or reads official test data.
"""

import itertools
import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ablate_offcitation_input_dev import score
from official_joint_experiment import ExperimentConfig, load_train_dev, make_model


def remove_sentences(text, sentences):
    for sentence in sentences:
        text = text.replace(sentence, "", 1)
    return re.sub(r"\s+", " ", text).strip()


def three_way_examples(dev):
    original, gold_removed, control_removed = [], [], []
    for row in dev:
        aux = row["aux"]
        if aux is None:
            continue
        candidates = [
            (sentence, bool(selected)) for index, (sentence, selected) in
            enumerate(zip(aux["window"], aux["gold_mask"]))
            if index != aux["center_slot"] and row["text"].count(sentence) == 1
        ]
        gold = [sentence for sentence, selected in candidates if selected]
        all_gold = [sentence for index, (sentence, selected) in
                    enumerate(zip(aux["window"], aux["gold_mask"]))
                    if index != aux["center_slot"] and selected]
        nongold = [sentence for sentence, selected in candidates if not selected]
        if not gold or len(gold) != len(all_gold) or len(nongold) < len(gold):
            continue
        control = min(
            itertools.combinations(nongold, len(gold)),
            key=lambda combo: sum(abs(a - b) for a, b in zip(
                sorted(map(len, gold)), sorted(map(len, combo))
            )),
        )
        gold_text = remove_sentences(row["text"], gold)
        control_text = remove_sentences(row["text"], control)
        if not gold_text or not control_text:
            continue
        original.append(row)
        gold_removed.append({**row, "text": gold_text})
        control_removed.append({**row, "text": control_text})
    assert len(original) == len(gold_removed) == len(control_removed) == 219
    return original, gold_removed, control_removed


def compact(result):
    return {
        "micro_f1": result["classification"]["micro_f1"],
        "strict_accuracy": result["classification"]["strict_accuracy"],
        "mean_gold_label_probability": result["mean_gold_label_probability"],
    }


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    config = ExperimentConfig()
    original, gold_removed, control_removed = three_way_examples(load_train_dev(config)["dev"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    output = {"split": "official dev", "paired_examples": len(original),
              "control": "remove equal count of closest-length non-gold off-citation sentences",
              "results": {}}
    for seed in (42, 43, 44):
        root = (Path("official_joint_runs") if seed == 42 else
                Path("official_joint_runs_multiseed") / f"seed_{seed}")
        for arm, directory in (("A", "classification_only"), ("C", "offcitation_only")):
            run_dir = root / directory
            tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer", local_files_only=True)
            model = make_model(config.model_id, len(tokenizer)).to(device)
            state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
            model.load_state_dict(state)
            baseline = compact(score(model, original, tokenizer, config, device))
            gold = compact(score(model, gold_removed, tokenizer, config, device))
            control = compact(score(model, control_removed, tokenizer, config, device))
            output["results"][f"{seed}:{arm}"] = {
                "original": baseline, "gold_removed": gold, "nongold_removed": control,
            }
            print(f"{seed} {arm}: F1 original={baseline['micro_f1']:.4f}, "
                  f"gold removed={gold['micro_f1']:.4f}, control removed={control['micro_f1']:.4f}",
                  flush=True)
            del model, state
            if device.type == "mps":
                torch.mps.empty_cache()
    path = Path("gold_vs_nongold_deletion_dev.json")
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
