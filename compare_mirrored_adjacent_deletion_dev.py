"""Position-matched off-citation deletion control on official dev.

For each example, one gold sentence neighbors the citing sentence on one side,
and one non-gold sentence neighbors it on the other side. We remove one or the
other and compare saved A/C classifiers. No training or test access.
"""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ablate_offcitation_input_dev import score
from compare_gold_control_deletion_dev import compact, remove_sentences
from official_joint_experiment import ExperimentConfig, load_train_dev, make_model


def mirrored_examples(dev, *, expected_size=139):
    original, gold_removed, control_removed = [], [], []
    for row in dev:
        aux = row["aux"]
        if aux is None:
            continue
        center = aux["center_slot"]
        gold_indices = [
            index for index, selected in enumerate(aux["gold_mask"])
            if index != center and selected
        ]
        if len(gold_indices) != 1 or abs(gold_indices[0] - center) != 1:
            continue
        gold_index = gold_indices[0]
        control_index = center - (gold_index - center)
        if not 0 <= control_index < len(aux["window"]):
            continue
        if aux["gold_mask"][control_index]:
            continue
        gold_sentence = aux["window"][gold_index]
        control_sentence = aux["window"][control_index]
        if row["text"].count(gold_sentence) != 1 or row["text"].count(control_sentence) != 1:
            continue
        original.append(row)
        gold_removed.append({**row, "text": remove_sentences(row["text"], [gold_sentence])})
        control_removed.append({**row, "text": remove_sentences(row["text"], [control_sentence])})
    assert len(original) == len(gold_removed) == len(control_removed)
    if expected_size is not None:
        assert len(original) == expected_size
    return original, gold_removed, control_removed


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    config = ExperimentConfig()
    original, gold_removed, control_removed = mirrored_examples(load_train_dev(config)["dev"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    output = {"split": "official dev", "paired_examples": len(original),
              "control": "opposite adjacent non-gold sentence, same sentence count",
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
                "gold_minus_control_micro_f1": gold["micro_f1"] - control["micro_f1"],
            }
            print(f"{seed} {arm}: F1 original={baseline['micro_f1']:.4f}, "
                  f"gold removed={gold['micro_f1']:.4f}, mirror control={control['micro_f1']:.4f}",
                  flush=True)
            del model, state
            if device.type == "mps":
                torch.mps.empty_cache()
    path = Path("mirrored_adjacent_deletion_dev.json")
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
