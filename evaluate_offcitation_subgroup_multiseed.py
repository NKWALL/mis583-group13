"""Evaluate saved A checkpoints on the 259 gold off-citation dev examples.

This diagnostic never opens test data or retrains models.
"""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from official_joint_experiment import (
    ExperimentConfig,
    evaluate_classification,
    load_train_dev,
    make_loader,
    make_model,
)


def has_offcitation_evidence(row):
    aux = row["aux"]
    return aux is not None and any(
        flag for index, flag in enumerate(aux["gold_mask"])
        if index != aux["center_slot"]
    )


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    config = ExperimentConfig()
    dev = load_train_dev(config)["dev"]
    subgroup = [row for row in dev if has_offcitation_evidence(row)]
    assert len(dev) == 2447 and len(subgroup) == 259
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    result = {"split": "official dev", "subgroup_examples": len(subgroup), "by_seed": {}}

    for seed in (42, 43, 44):
        root = (Path("official_joint_runs") if seed == 42 else
                Path("official_joint_runs_multiseed") / f"seed_{seed}")
        run_dir = root / "classification_only"
        tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer", local_files_only=True)
        model = make_model(config.model_id, len(tokenizer)).to(device)
        state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        metrics = evaluate_classification(
            model, make_loader(subgroup, tokenizer, config, shuffle=False, include_aux=False), device
        )
        result["by_seed"][str(seed)] = metrics
        print(f"seed {seed}: micro-F1={metrics['micro_f1']:.4f}", flush=True)
        del model, state
        if device.type == "mps":
            torch.mps.empty_cache()

    path = Path("offcitation_subgroup_multiseed.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
