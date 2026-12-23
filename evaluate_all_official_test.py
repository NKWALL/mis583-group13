"""One-shot official test evaluation for the frozen 5 arms x 3 seeds.

Default invocation is a dry run: it checks all dev summaries, tokenizers and
checkpoints without downloading, opening or evaluating the official test.
Only --run-test downloads/opens test and evaluates all 15 saved checkpoints.
No test metric is printed until a complete, exclusive output has been saved.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import tempfile
from datetime import datetime, timezone

from official_joint_experiment import (
    ExperimentConfig, LABELS, choose_device, classification_metrics,
    config_json, load_official_split, make_loader, make_model, move_inputs,
)
from train_extended_variants import VARIANTS


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "official_test_15_runs_frozen.json"
ATTEMPT_LOG = ROOT / "official_test_attempts.jsonl"
ARM_DIRS = {
    "A": "classification_only",
    "B": "joint_selection",
    "C": "offcitation_only",
    "D": "combined_selection",
    "Bplus": "strong_general_selection",
}
EXPECTED_RHO = 4.943357321618113
EXPECTED_TEST_EXAMPLES = 3313


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_config(arm: str, seed: int) -> dict:
    output_dir = (
        Path("official_joint_runs") if seed == 42 else
        ROOT / "official_joint_runs_multiseed" / f"seed_{seed}"
    )
    result = config_json(ExperimentConfig(output_dir=output_dir, seed=seed))
    if arm in ("C", "D", "Bplus"):
        spec = VARIANTS[arm]
        result.update({
            "variant": arm,
            "lambda_all": spec["lambda_all"],
            "lambda_off": spec["lambda_off"],
            "rho": EXPECTED_RHO,
            "selection_threshold": 0.5,
        })
    return result


def validate_runs() -> list[dict]:
    runs = []
    for seed in (42, 43, 44):
        base = ROOT / "official_joint_runs" if seed == 42 else (
            ROOT / "official_joint_runs_multiseed" / f"seed_{seed}"
        )
        for arm, directory in ARM_DIRS.items():
            run_dir = base / directory
            metrics_path = run_dir / "dev_metrics.json"
            checkpoint = run_dir / "best_model.pt"
            tokenizer_dir = run_dir / "tokenizer"
            for path in (metrics_path, checkpoint, tokenizer_dir / "tokenizer.json"):
                if not path.exists():
                    raise FileNotFoundError(path)
            saved = json.loads(metrics_path.read_text(encoding="utf-8"))
            expected = expected_config(arm, seed)
            if saved["config"] != expected:
                raise ValueError(f"Saved config differs from frozen plan: {metrics_path}")
            expected_name = arm if arm in VARIANTS else directory
            if saved["arm"] != expected_name:
                raise ValueError(f"Unexpected arm in {metrics_path}: {saved['arm']}")
            if (saved["train_classification_examples"] != 5491 or
                    saved["dev_classification_examples"] != 2447 or
                    saved["train_aligned_examples"] != 4998):
                raise ValueError(f"Unexpected dataset counts in {metrics_path}")
            best = saved["best_dev_classification"]
            if best["epoch"] != max(saved["history"], key=lambda x: x["micro_f1"])["epoch"]:
                raise ValueError(f"Best epoch does not match history: {metrics_path}")
            runs.append({
                "arm": arm,
                "seed": seed,
                "run_dir": run_dir,
                "checkpoint_sha256": sha256(checkpoint),
                "tokenizer_sha256": sha256(tokenizer_dir / "tokenizer.json"),
                "config": saved["config"],
                "best_dev_epoch": best["epoch"],
                "best_dev_micro_f1": best["micro_f1"],
            })
    if len(runs) != 15:
        raise ValueError("Frozen plan must contain exactly 15 runs")
    return runs


def evaluate_run(run: dict, test_rows: list[dict], device) -> dict:
    import torch
    from transformers import AutoTokenizer

    config = ExperimentConfig(
        output_dir=run["run_dir"].parent,
        seed=run["seed"],
        allow_cpu_training=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(run["run_dir"] / "tokenizer")
    model = make_model(config.model_id, len(tokenizer)).to(device)
    state = torch.load(run["run_dir"] / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    loader = make_loader(test_rows, tokenizer, config, shuffle=False, include_aux=False)

    gold, predictions, per_example = [], [], []
    model.eval()
    offset = 0
    with torch.no_grad():
        for batch in loader:
            probabilities = torch.sigmoid(
                model.classify(move_inputs(batch["class_inputs"], device))
            ).cpu().tolist()
            true = batch["labels"].int().tolist()
            guessed = [[int(value >= 0.5) for value in row] for row in probabilities]
            for row, y, p, guess in zip(
                test_rows[offset:offset + len(true)], true, probabilities, guessed
            ):
                per_example.append({
                    "id": row["id"], "gold": y,
                    "probabilities": p, "predicted": guess,
                })
            gold.extend(true)
            predictions.extend(guessed)
            offset += len(true)
    if offset != len(test_rows):
        raise ValueError(f"Incomplete inference for {run['arm']} seed {run['seed']}")
    result = {
        "arm": run["arm"], "seed": run["seed"],
        "best_dev_epoch": run["best_dev_epoch"],
        "best_dev_micro_f1": run["best_dev_micro_f1"],
        "checkpoint_sha256": run["checkpoint_sha256"],
        "tokenizer_sha256": run["tokenizer_sha256"],
        "saved_training_config": run["config"],
        "metrics": classification_metrics(gold, predictions),
        "per_example": per_example,
    }
    del model, state, loader
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def summarize(results: list[dict]) -> dict:
    summary = {}
    for arm in ARM_DIRS:
        arm_results = [run for run in results if run["arm"] == arm]
        if len(arm_results) != 3:
            raise ValueError(f"Expected three test runs for {arm}")
        summary[arm] = {}
        for metric in ("micro_f1", "macro_f1", "strict_accuracy"):
            values = [run["metrics"][metric] for run in arm_results]
            summary[arm][metric] = {
                "by_seed": dict(zip((42, 43, 44), values)),
                "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values),
            }
    return summary


def write_once(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Test output already exists: {path}")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=".official_test_", suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.link(temporary, path)  # Fails if another result already exists.
    finally:
        temporary.unlink(missing_ok=True)


def log_attempt(status: str, **details) -> None:
    entry = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        **details,
    }
    with ATTEMPT_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def verify_paper_disjointness(test_rows: list[dict]) -> None:
    split_papers = {}
    for split in ("train", "dev"):
        rows = load_official_split(ROOT / "official_classification_5_context" / f"{split}.json")
        split_papers[split] = {row["id"].split("_")[0] for row in rows}
    test_papers = {row["id"].split("_")[0] for row in test_rows}
    for split, papers in split_papers.items():
        overlap = test_papers & papers
        if overlap:
            raise ValueError(f"Official test shares {len(overlap)} paper IDs with {split}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-test", action="store_true", help="Explicitly open official test and evaluate all 15 runs")
    args = parser.parse_args()
    os.chdir(ROOT)  # Saved seed-42 paths are relative to this project directory.
    runs = validate_runs()
    if OUTPUT.exists():
        raise FileExistsError(f"Official test output already exists: {OUTPUT}")
    if not args.run_test:
        print(f"Dry run passed: {len(runs)} frozen checkpoints and configs validated.")
        print("Official test was not downloaded, opened or evaluated.")
        return

    import torch
    import transformers
    from download_official_multicite import download_split

    log_attempt("started", script_sha256=sha256(Path(__file__)))
    try:
        device = choose_device(torch, allow_cpu=False)
        print(f"Evaluating all 15 frozen runs on {device}; no test scores will be printed.")
        test_path = download_split("test", ROOT / "official_classification_5_context")
        test_rows = load_official_split(test_path)
        if len(test_rows) != EXPECTED_TEST_EXAMPLES:
            raise ValueError(f"Unexpected official test size: {len(test_rows)}")
        verify_paper_disjointness(test_rows)
        results = [evaluate_run(run, test_rows, device) for run in runs]
        payload = {
            "protocol": "frozen-dev-best-epoch-test-once-v1",
            "labels": LABELS,
            "classification_threshold": 0.5,
            "official_test_examples": len(test_rows),
            "official_test_sha256": sha256(test_path),
            "environment": {
                "device": str(device),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "python": sys.version,
                "platform": platform.platform(),
            },
            "summary": summarize(results),
            "runs": results,
        }
        write_once(OUTPUT, payload)
        log_attempt("completed", output_sha256=sha256(OUTPUT))
    except BaseException as error:
        log_attempt("failed", error_type=type(error).__name__, error_message=str(error))
        raise
    print(f"Saved all 15 official test runs and per-example probabilities to {OUTPUT}")


if __name__ == "__main__":
    main()
