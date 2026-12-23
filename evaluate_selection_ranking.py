"""Threshold-independent selection evaluation on aligned official dev only.

Loads saved B/C/D/B+ checkpoints from seeds 42, 43, and 44. Never trains or
opens the official test split. Saves each completed model result immediately.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch
from sklearn.metrics import average_precision_score
from transformers import AutoTokenizer

from official_joint_experiment import (
    ExperimentConfig, load_train_dev, make_loader, make_model, move_inputs,
)


ROOT = Path(__file__).resolve().parent
FOLDERS = {
    "B": "joint_selection",
    "C": "offcitation_only",
    "D": "combined_selection",
    "Bplus": "strong_general_selection",
}


def evaluate(model, loader, device, *, expected_counts=(2220, 8850, 302)) -> dict:
    truth: list[int] = []
    scores: list[float] = []
    evaluated = 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            aux = batch["aux"]
            if aux is None:
                continue
            logits = model.select(
                move_inputs(aux["inputs"], device), aux["positions"].to(device)
            )
            probabilities = torch.sigmoid(logits).cpu()
            for i in range(len(aux["targets"])):
                evaluated += 1
                for j in range(aux["targets"].shape[1]):
                    if not bool(aux["mask"][i, j]) or j == aux["centers"][i]:
                        continue
                    truth.append(int(aux["targets"][i, j]))
                    scores.append(float(probabilities[i, j]))
    if expected_counts is not None and (evaluated, len(truth), sum(truth)) != expected_counts:
        raise ValueError(f"Unexpected dev selection counts: {(evaluated, len(truth), sum(truth))}")

    top_count = sum(truth)
    if not top_count:
        raise ValueError("Evidence ranking requires at least one positive")
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    true_in_top = sum(truth[i] for i in ranked[:top_count])
    predicted = [score >= 0.5 for score in scores]
    tp = sum(gold and guess for gold, guess in zip(truth, predicted))
    fp = sum(not gold and guess for gold, guess in zip(truth, predicted))
    return {
        "evaluated_examples": evaluated,
        "candidate_sentences": len(truth),
        "gold_positives": top_count,
        "positive_prevalence": top_count / len(truth),
        "average_precision": float(average_precision_score(truth, scores)),
        f"recall_at_{top_count}_predictions": true_in_top / top_count,
        "tp_at_0_5": tp,
        "fp_at_0_5": fp,
    }


def main() -> None:
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        raise RuntimeError("No GPU available; run from an ordinary Mac Terminal with MPS")
    config = ExperimentConfig()
    dev_rows = load_train_dev(config)["dev"]
    output = ROOT / "selection_ranking_dev.json"
    results = json.loads(output.read_text()) if output.exists() else {}

    for seed in (42, 43, 44):
        base = ROOT / ("official_joint_runs" if seed == 42 else "official_joint_runs_multiseed")
        if seed != 42:
            base = base / f"seed_{seed}"
        for arm, folder in FOLDERS.items():
            key = f"{seed}:{arm}"
            if key in results:
                print(f"Reusing {key}", flush=True)
                continue
            run_dir = base / folder
            tokenizer = AutoTokenizer.from_pretrained(run_dir / "tokenizer", local_files_only=True)
            model = make_model(config.model_id, len(tokenizer)).to(device)
            state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
            model.load_state_dict(state)
            loader = make_loader(dev_rows, tokenizer, config, shuffle=False, include_aux=True)
            result = evaluate(model, loader, device)

            if arm == "B":
                extra = json.loads((run_dir / "offcitation_dev_metrics.json").read_text())
                expected = extra["off_citation_model" if seed == 42 else "off_citation"]
            else:
                metrics = json.loads((run_dir / "dev_metrics.json").read_text())
                expected = metrics["selection_at_best_classification_epoch"]["off_citation"]
            if (result["tp_at_0_5"], result["fp_at_0_5"]) != (expected["tp"], expected["fp"]):
                raise ValueError(f"Threshold 0.5 reproduction failed for {key}")

            results[key] = result
            output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
            print(f"{key}: AP={result['average_precision']:.4f}, "
                  f"recall@302={result['recall_at_302_predictions']:.4f}, "
                  f"TP@0.5={result['tp_at_0_5']}", flush=True)
            del model, state, tokenizer, loader
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
