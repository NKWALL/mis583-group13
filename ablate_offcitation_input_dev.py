"""Remove gold off-citation sentences from dev input and re-evaluate saved A/C.

Diagnostic only: no training, no test data, no checkpoint changes. Removing text
changes input distribution, so results cannot by themselves prove a mechanism.
"""

import json
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer

from official_joint_experiment import (
    ExperimentConfig,
    classification_metrics,
    label_vector,
    load_train_dev,
    make_loader,
    make_model,
    move_inputs,
)


ARMS = {"A": "classification_only", "C": "offcitation_only"}


def paired_examples(dev):
    original, removed = [], []
    for row in dev:
        aux = row["aux"]
        if aux is None:
            continue
        gold = [
            sentence for index, (sentence, selected) in
            enumerate(zip(aux["window"], aux["gold_mask"]))
            if index != aux["center_slot"] and selected
        ]
        if not gold or any(row["text"].count(sentence) != 1 for sentence in gold):
            continue
        text = row["text"]
        for sentence in gold:
            text = text.replace(sentence, "", 1)
        text = re.sub(r"\s+", " ", text).strip()
        if not text or text == row["text"]:
            continue
        original.append(row)
        removed.append({**row, "text": text})
    assert len(original) == len(removed) == 258
    return original, removed


def score(model, rows, tokenizer, config, device):
    gold, pred, mean_gold_prob = [], [], []
    model.eval()
    loader = make_loader(rows, tokenizer, config, shuffle=False, include_aux=False)
    with torch.inference_mode():
        for batch in loader:
            prob = torch.sigmoid(model.classify(move_inputs(batch["class_inputs"], device))).cpu()
            labels = batch["labels"].int()
            gold.extend(labels.tolist())
            pred.extend((prob >= 0.5).int().tolist())
            mean_gold_prob.extend(
                prob[i][labels[i].bool()].mean().item() for i in range(len(labels))
            )
    return {
        "classification": classification_metrics(gold, pred),
        "mean_gold_label_probability": sum(mean_gold_prob) / len(mean_gold_prob),
        "predicted_labels": pred,
        "gold_labels": gold,
    }


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    config = ExperimentConfig()
    original, removed = paired_examples(load_train_dev(config)["dev"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    output = {
        "scope": "258 aligned official dev examples with exactly removable gold off-citation sentences",
        "device": str(device),
        "by_seed_and_arm": {},
    }
    for seed in (42, 43, 44):
        root = (Path("official_joint_runs") if seed == 42 else
                Path("official_joint_runs_multiseed") / f"seed_{seed}")
        for arm, directory in ARMS.items():
            run_dir = root / directory
            tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer", local_files_only=True)
            model = make_model(config.model_id, len(tokenizer)).to(device)
            state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
            model.load_state_dict(state)
            before = score(model, original, tokenizer, config, device)
            after = score(model, removed, tokenizer, config, device)
            before_correct = [a == b for a, b in zip(before["gold_labels"], before["predicted_labels"])]
            after_correct = [a == b for a, b in zip(after["gold_labels"], after["predicted_labels"])]
            output["by_seed_and_arm"][f"{seed}:{arm}"] = {
                "before": {k: v for k, v in before.items() if k not in ("predicted_labels", "gold_labels")},
                "after": {k: v for k, v in after.items() if k not in ("predicted_labels", "gold_labels")},
                "changed_prediction_examples": sum(a != b for a, b in zip(before["predicted_labels"], after["predicted_labels"])),
                "correct_to_incorrect": sum(a and not b for a, b in zip(before_correct, after_correct)),
                "incorrect_to_correct": sum(not a and b for a, b in zip(before_correct, after_correct)),
            }
            print(f"{seed} {arm}: micro-F1 {before['classification']['micro_f1']:.4f} -> {after['classification']['micro_f1']:.4f}; "
                  f"gold-label probability {before['mean_gold_label_probability']:.4f} -> {after['mean_gold_label_probability']:.4f}", flush=True)
            del model, state
            if device.type == "mps":
                torch.mps.empty_cache()
    path = Path("offcitation_input_ablation_dev.json")
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
