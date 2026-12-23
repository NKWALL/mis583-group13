"""Train and evaluate the final corrected MultiCite experiment."""

from __future__ import annotations

import argparse
import fcntl
from datetime import datetime, timezone
from pathlib import Path
import os
from statistics import mean, stdev
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from audit_multicite import load_json
from evaluate_all_official_test import (
    ARM_DIRS, EXPECTED_TEST_EXAMPLES, evaluate_run, sha256, summarize,
    verify_paper_disjointness, write_once,
)
from official_joint_experiment import (
    ExperimentConfig, choose_device, config_json, load_official_split, load_train_dev,
    subset_rows, train_one,
)
from train_extended_variants import VARIANTS, train_variant, training_offcitation_counts

SEEDS = (42, 43, 44)
OFFICIAL = ROOT / "official_classification_5_context"
ALIGNMENT = HERE / "aligned_examples.json"
AUDIT = HERE / "data_audit.json"
MANIFEST = HERE / "manifest.json"
TEST_HASH = "bf018fcab6edcb1cb30170b4e77ef08ba7daf130ebba11337df72f45e565d315"
TEST_OUTPUT = HERE / "test_results.json"
CAP = 5.0


def config(seed, smoke=False):
    return ExperimentConfig(
        official_dir=OFFICIAL, aligned_path=ALIGNMENT,
        output_dir=HERE / ("smoke" if smoke else "checkpoints") / f"seed_{seed}",
        seed=seed, epochs=1 if smoke else 3, train_limit=12 if smoke else None,
        dev_limit=12 if smoke else None,
    )


def make_data():
    data = load_train_dev(config(SEEDS[0]))
    audit = load_json(AUDIT)
    for path, digest in audit["source_sha256"].items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f"The aligned data source has changed: {path}")
    for split, rows in data.items():
        aligned = [r["aux"] for r in rows if r["aux"] is not None]
        if (len(rows), len(aligned)) != (audit[split]["classification_examples"], audit[split]["aligned_examples"]):
            raise ValueError(f"{split} does not match the alignment audit")
        if any(
            a["gold_mask"] != [s in set(a["gold_sentence_ids"]) for s in a["window_sentence_ids"]]
            or not a["gold_mask"][a["center_slot"]]
            for a in aligned
        ):
            raise ValueError(f"{split} contains inconsistent auxiliary labels")
        print(f"{split}: {len(rows)} classification, {len(aligned)} auxiliary", flush=True)
    pos, neg = training_offcitation_counts(data["train"])
    if not pos or not neg:
        raise ValueError("Cannot derive a class weight without both classes")
    rho = min(CAP, (neg / pos) ** 0.5)
    settings = {
        "scope": "verified in-window off-citation candidates in official Train",
        "positives": pos, "negatives": neg, "cap": CAP, "rho": rho, "applied_to": ["C","D"],
    }
    print(f"Train-derived rho = min({CAP:g}, sqrt({neg}/{pos})) = {rho:.12f}", flush=True)
    return data, settings


def declared_config(arm, experiment, rho):
    settings = config_json(experiment)
    if arm in VARIANTS:
        spec = VARIANTS[arm]
        settings.update(
            variant=arm, lambda_all=spec["lambda_all"], lambda_off=spec["lambda_off"],
            rho=rho, selection_threshold=0.5,
        )
    return settings


def freeze(weight, device, torch, transformers):
    dependencies = (
        ALIGNMENT, AUDIT, HERE / "prepare_data.py", Path(__file__),
        ROOT / "alignment_rerun" / "build_aligned_data.py", ROOT / "audit_multicite.py",
        ROOT / "official_joint_experiment.py", ROOT / "train_extended_variants.py",
        ROOT / "evaluate_all_official_test.py",
    )
    plan = {
        "protocol": "full-rerun-train-derived-weight",
        "dependencies": {str(path.relative_to(ROOT)): sha256(path) for path in dependencies},
        "weight": weight, "seeds": list(SEEDS), "arms": list(ARM_DIRS),
        "run_configs": {
            f"{seed}:{arm}":declared_config(arm, config(seed), weight["rho"])
            for seed in SEEDS for arm in ARM_DIRS
        },
        "environment": {"device":str(device), "torch":torch.__version__, "transformers":transformers.__version__},
        "official_test_sha256": TEST_HASH,
        "prior_test_access": "Official test previously evaluated. Choose checkpoints on full Dev only.",
    }
    if MANIFEST.exists():
        if load_json(MANIFEST) != plan:
            raise ValueError("Data, formula, code, or settings changed since this run started")
    else:
        write_once(MANIFEST,plan)


def fit(arm, data, experiment, rho):
    print(f"Starting {arm} seed {experiment.seed}", flush=True)
    if arm in ("A","B"):
        result = train_one(data, experiment, use_aux=(arm == "B"))
    else:
        result = train_variant(arm, data, experiment, rho)
    assert result["config"] == declared_config(arm, experiment, rho)
    print(f"Finished {arm} seed {experiment.seed}: Dev micro-F1={result['best_dev_classification']['micro_f1']:.6f}", flush=True)


def checkpoint_runs(data, weight):
    manifest = load_json(MANIFEST)
    if manifest["weight"] != weight:
        raise ValueError("Checkpoint settings disagree with the weight derived from Train")
    alignment_count = sum(r["aux"] is not None for r in data["train"])
    runs = []
    for seed in SEEDS:
        for arm, name in ARM_DIRS.items():
            folder = config(seed).output_dir / name
            record = load_json(folder / "dev_metrics.json")
            if (
                record["config"] != manifest["run_configs"][f"{seed}:{arm}"]
                or record["arm"] != (arm if arm in VARIANTS else name)
                or len(record["history"]) != config(seed).epochs
                or record["train_classification_examples"] != len(data["train"])
                or record["dev_classification_examples"] != len(data["dev"])
                or record["train_aligned_examples"] != alignment_count
            ):
                raise ValueError(f"Unexpected checkpoint provenance at {folder}")
            best = max(record["history"],key=lambda epoch:epoch["micro_f1"])
            if best != record["best_dev_classification"]:
                raise ValueError(f"Checkpoint comes from the wrong Dev epoch at {folder}")
            runs.append({
                "arm":arm, "seed":seed, "run_dir":folder, "config":record["config"],
                "best_dev_epoch":best["epoch"], "best_dev_micro_f1":best["micro_f1"],
                "checkpoint_sha256":sha256(folder/"best_model.pt"),
                "tokenizer_sha256":sha256(folder/"tokenizer"/"tokenizer.json"),
            })
    return runs


def test_all(runs, device):
    manifest_hash=sha256(MANIFEST)
    if TEST_OUTPUT.exists():
        result=load_json(TEST_OUTPUT)
        expected={ (r["seed"], r["arm"], r["checkpoint_sha256"]) for r in runs }
        actual={ (r["seed"], r["arm"], r["checkpoint_sha256"]) for r in result["runs"] }
        if result["manifest_sha256"]!=manifest_hash or actual!=expected or len(result["runs"])!=len(runs):
            raise ValueError("The saved evaluation belongs to different checkpoints")
        return result
    test_file = OFFICIAL / "test.json"
    if sha256(test_file) != TEST_HASH:
        raise ValueError("The official Test file checksum has changed")
    test = load_official_split(test_file)
    if len(test) != EXPECTED_TEST_EXAMPLES:
        raise ValueError("Unexpected official Test size")
    verify_paper_disjointness(test)
    results = []
    for run in runs:
        result = evaluate_run(run, test, device)
        results.append(result)
        print(f"Finished Test inference for {run['arm']} seed {run['seed']}", flush=True)
    out = {
        "manifest_sha256":manifest_hash,"test_sha256":TEST_HASH,
        "examples":len(test),"classification_threshold":0.5,
        "summary":summarize(results),"runs":results,
    }
    write_once(TEST_OUTPUT,out)
    return out


def report(runs, weight, diagnostics, tested):
    audit = load_json(AUDIT)
    lines=[
        "# MultiCite 期末正式實驗","",
        f"新版 Train 含 {weight['positives']:,} 個句外正例、{weight['negatives']:,} 個句外負例。",
        f"C 與 D 的句外正例權重根據這份 Train 計算為 ρ = {weight['rho']:.6f}。",
        f"選句資料對齊數為 Train {audit['train']['aligned_examples']:,}、Dev {audit['dev']['aligned_examples']:,}。",
        "完整資料用於引用目的分類。官方 Test 切分曾用於前版實驗，本版依完整 Dev 選 checkpoint。",
        "", "| 組別 | Dev micro-F1 平均 ± SD | Test micro-F1 平均 ± SD |",
        "|---|---:|---:|",
    ]
    for arm in ARM_DIRS:
        dev = [r["best_dev_micro_f1"] for r in runs if r["arm"]==arm]
        test = tested["summary"][arm]["micro_f1"]
        name=arm.replace("Bplus","B+")
        lines.append(f"| {name} | {mean(dev):.4f} ± {stdev(dev):.4f} | {test['mean']:.4f} ± {test['sample_sd']:.4f} |")
    lines.extend(["","| 組別 | Dev Recall@0.5 | Dev AP |","|---|---:|---:|"])
    for arm in list(ARM_DIRS)[1:]:
        scores=[diagnostics["runs"][f"{s}:{arm}"]["evidence"] for s in SEEDS]
        lines.append(f"| {arm.replace('Bplus','B+')} | {mean(r['recall'] for r in scores):.4f} | {mean(r['average_precision'] for r in scores):.4f} |")
    temporary = HERE / "results.tmp"
    temporary.write_text("\n".join(lines)+"\n", encoding="utf-8")
    temporary.replace(HERE / "results.md")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("check","smoke","run"))
    args=parser.parse_args()
    os.chdir(ROOT)
    data, weight=make_data()
    if args.step=="check":
        return
    import torch
    import transformers
    device=choose_device(torch,allow_cpu=False)
    if args.step=="smoke":
        cfg=config(SEEDS[0],smoke=True)
        small={split:subset_rows(rows,12,cfg.seed) for split,rows in data.items()}
        for arm in ("B","D"):
            fit(arm,small,cfg,weight["rho"])
        return
    with (HERE / "run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze(weight,device,torch,transformers)
        print(datetime.now(timezone.utc).isoformat(), "running on", str(device),flush=True)
        for seed in SEEDS:
            for arm in ARM_DIRS:
                fit(arm,data,config(seed),weight["rho"])
        runs=checkpoint_runs(data,weight)
        from final_dev_diagnostics import run_diagnostics
        diagnostics=run_diagnostics(runs,data,device)
        results=test_all(runs,device)
        report(runs,weight,diagnostics,results)
        print(f"Completed all training and evaluations: {HERE / 'results.md'}",flush=True)


if __name__=="__main__":
    main()

