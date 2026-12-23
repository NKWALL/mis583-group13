"""Run the two missing cells of the MultiCite 2x2 ablation."""

from __future__ import annotations

import argparse
from dataclasses import replace
import fcntl
import gc
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FORMAL = ROOT / "final_rerun_2026-12-13"
sys.path[:0] = [str(ROOT), str(FORMAL)]

from audit_multicite import load_json
from evaluate_all_official_test import evaluate_run, sha256, verify_paper_disjointness, write_once
from evaluate_selection_ranking import evaluate as rank_selection
from official_joint_experiment import choose_device, load_official_split, make_loader, make_model, subset_rows
from run_final import SEEDS, TEST_HASH, config as formal_config, declared_config, make_data
from train_extended_variants import train_variant, training_offcitation_counts
from train_weighted_all import configuration as b_weighted_config, train as train_b_weighted

CELLS = ("B weighted", "C unweighted")
NAMES = ("B", "B weighted", "C unweighted", "C")
MANIFEST = HERE / "manifest.json"


def current_config(seed, *, smoke=False):
    cfg = formal_config(seed, smoke=smoke)
    return replace(cfg, output_dir=HERE / ("smoke" if smoke else "checkpoints") / f"seed_{seed}")


def plan_checks(weight, torch, transformers, device):
    manifest = load_json(FORMAL / "manifest.json")
    env = {"device": str(device), "torch": torch.__version__, "transformers": transformers.__version__}
    if env != manifest["environment"] or weight != manifest["weight"]:
        raise ValueError("The supplemental training environment or Train weight differs from the formal experiment")
    for file, expected in manifest["dependencies"].items():
        if sha256(ROOT / file) != expected:
            raise ValueError(f"A formal dependency has changed: {file}")
    test_path = FORMAL / "test_results.json"
    dev_path = FORMAL / "dev_diagnostics.json"
    formal_test = load_json(test_path)
    formal_dev = load_json(dev_path)
    manifest_sha = sha256(FORMAL / "manifest.json")
    if formal_test["manifest_sha256"] != manifest_sha or formal_dev["manifest"]["training_manifest_sha256"] != manifest_sha:
        raise ValueError("Formal evaluations were generated from different manifests")
    if formal_test["test_sha256"] != TEST_HASH or formal_test["classification_threshold"] != 0.5:
        raise ValueError("Formal test data or threshold does not match supplemental design")

    runs = {}
    for run in formal_test["runs"]:
        arm, seed = run["arm"], run["seed"]
        if arm not in ("B", "C"):
            continue
        key = f"{seed}:{arm}"
        expected = manifest["run_configs"][key]
        if run["saved_training_config"] != expected:
            raise ValueError(f"Formal test config mismatch for {key}")
        if formal_dev["runs"][key]["checkpoint_sha256"] != run["checkpoint_sha256"]:
            raise ValueError(f"Formal Dev and Test used different checkpoints for {key}")
        folder = Path(expected["output_dir"]) / ("joint_selection" if arm == "B" else "offcitation_only")
        if sha256(folder / "best_model.pt") != run["checkpoint_sha256"]:
            raise ValueError(f"Formal checkpoint mismatch for {key}")
        runs[key] = run
    if set(runs) != {f"{s}:{a}" for s in SEEDS for a in ("B", "C")}:
        raise ValueError("Formal B/C references do not cover the three seeds")

    payload = {
        "purpose": "TA-feedback supplemental 2x2; official Test results were previously observed",
        "formal_run": {
            "manifest_sha256": manifest_sha, "test_results_sha256": sha256(test_path),
            "dev_diagnostics_sha256": sha256(dev_path),
        },
        "source_sha256": {path.name: sha256(path) for path in (
            Path(__file__), HERE / "train_weighted_all.py",
        )},
        "seeds":list(SEEDS), "lambda_aux":0.3, "rho_weighted":weight["rho"],
        "training_counts":weight, "threshold":0.5,"official_test_sha256":TEST_HASH,
        "environment":env,
        "configs": {
            f"{seed}:{name}": (
                b_weighted_config(current_config(seed), weight["rho"]) if name == "B weighted"
                else declared_config("C",current_config(seed),1.0)
            )
            for seed in SEEDS for name in CELLS
        },
        "cell_design": {
            "B": ["all sentences", "uniform"],
            "B weighted": ["all sentences", "weight off-citation positives"],
            "C unweighted": ["off-citation sentences only", "uniform"],
            "C": ["off-citation sentences only", "weight off-citation positives"],
        },
    }
    if MANIFEST.exists():
        if load_json(MANIFEST) != payload:
            raise ValueError("The supplemental run manifest differs from the requested configuration")
    else:
        write_once(MANIFEST, payload)
    return payload, runs, formal_dev["runs"]


def fit(name, data, cfg, rho):
    print(f"Starting {name} seed {cfg.seed}", flush=True)
    if name == "B weighted":
        summary = train_b_weighted(data,cfg,rho)
        folder = cfg.output_dir / "B_weighted"
    else:
        summary = train_variant("C",data,cfg,1.0)
        folder = cfg.output_dir / "offcitation_only"
    print(f"Finished {name} seed {cfg.seed}: Dev micro-F1={summary['best_dev_classification']['micro_f1']:.6f}", flush=True)
    return summary, folder


def audit_loss(rho):
    import torch
    import torch.nn.functional as F
    from train_extended_variants import selection_losses
    from train_weighted_all import weighted_all_sentences

    logits=torch.tensor([[0.2, -0.7, 0.3, 1.1, -0.2]],dtype=torch.float64)
    labels=torch.tensor([[0, 0, 1, 1, 1]],dtype=torch.float64)
    valid=torch.tensor([[1, 1, 1, 1, 0]],dtype=torch.bool)
    centers=[2]
    element=F.binary_cross_entropy_with_logits(logits,labels,reduction="none")
    all1, off1=selection_losses(logits,labels,valid,centers,1.0)
    _, off_weighted=selection_losses(logits,labels,valid,centers,rho)
    weights=torch.tensor([[1,1,1,rho,0]],dtype=torch.float64)
    assert torch.allclose(weighted_all_sentences(logits,labels,valid,centers,1.0),all1)
    assert torch.allclose(weighted_all_sentences(logits,labels,valid,centers,rho),(element * weights).sum()/weights.sum())
    assert torch.allclose(off1,element[0,[0,1,3]].mean())
    assert torch.allclose(off_weighted,(element[0,0]+element[0,1]+rho*element[0,3])/(2+rho))
    print("Loss checks passed: scope, citing-sentence weight, padding, and normalization.",flush=True)


def run_info(name, seed, record, folder, frozen, data):
    best = max(record["history"],key=lambda epoch:epoch["micro_f1"])
    key=f"{seed}:{name}"
    if record["config"]!=frozen["configs"][key] or best!=record["best_dev_classification"]:
        raise ValueError(f"Unexpected training config or checkpoint selection for {key}")
    if (
        len(record["history"])!=3 or record["train_classification_examples"]!=len(data["train"])
        or record["dev_classification_examples"]!=len(data["dev"])
        or record["train_aligned_examples"]!=sum(row["aux"] is not None for row in data["train"])
    ):
        raise ValueError(f"Unexpected dataset or training history for {key}")
    return {
        "arm":name, "seed":seed,"run_dir":folder,"config":record["config"],
        "checkpoint_sha256":sha256(folder/"best_model.pt"),
        "tokenizer_sha256":sha256(folder/"tokenizer"/"tokenizer.json"),
        "best_dev_epoch":best["epoch"],"best_dev_micro_f1":best["micro_f1"],
        "expected_evidence": record["selection_at_best_classification_epoch"]["off_citation"],
    }


def eval_dev(run, dev, device):
    import torch
    from transformers import AutoTokenizer
    folder=run["run_dir"]
    cfg=current_config(run["seed"])
    tokenizer=AutoTokenizer.from_pretrained(folder/"tokenizer",local_files_only=True)
    model=make_model(cfg.model_id,len(tokenizer)).to(device)
    state=torch.load(folder/"best_model.pt",map_location=device,weights_only=True)
    model.load_state_dict(state,strict=True)
    loader=make_loader(dev,tokenizer,cfg,False,True)
    gold, nongold = training_offcitation_counts(dev)
    metric=rank_selection(
        model, loader, device,
        expected_counts=(sum(r["aux"] is not None for r in dev),gold+nongold,gold),
    )
    saved=run["expected_evidence"]
    tp,fp=metric["tp_at_0_5"],metric["fp_at_0_5"]
    if (tp,fp)!=(saved["tp"],saved["fp"]):
        raise ValueError("Dev rank evaluation did not reproduce the saved fixed-threshold evaluation")
    del model, state
    gc.collect()
    if device.type=="mps":
        torch.mps.empty_cache()
    else:
        torch.cuda.empty_cache()
    return {**metric,"recall":tp/gold,"precision":tp/max(1,tp+fp),"f1":2*tp/(gold+tp+fp)}


def evaluate(runs, data, device, references, formal_dev):
    path=ROOT/"official_classification_5_context"/"test.json"
    if sha256(path)!=TEST_HASH:
        raise ValueError("Official Test differs from the frozen classification split")
    test=load_official_split(path)
    verify_paper_disjointness(test)
    expected=[(row["id"],row["gold"]) for row in next(iter(references.values()))["per_example"]]
    if len(test)!=3313 or [row["id"] for row in test]!=[example_id for example_id,_ in expected]:
        raise ValueError("Supplemental Test ordering differs from the formal evaluation")
    output = {}
    for key,run in references.items():
        output[key] = {
            "best_dev_micro_f1":run["best_dev_micro_f1"], "test_micro_f1":run["metrics"]["micro_f1"],
            "checkpoint_sha256":run["checkpoint_sha256"], "evidence":formal_dev[key]["evidence"],
        }
    dst=HERE/"evaluations"
    dst.mkdir(exist_ok=True)
    manifest_sha=sha256(MANIFEST)
    for run in runs:
        label,seed=run["arm"],run["seed"]
        key=f"{seed}:{label}"
        out=dst/f"{seed}_{label.replace(' ','_')}.json"
        if out.exists():
            scored=load_json(out)
            if scored["manifest_sha256"]!=manifest_sha or scored["test"]["checkpoint_sha256"]!=run["checkpoint_sha256"]:
                raise ValueError(f"Saved supplemental result has different provenance: {key}")
        else:
            scored={
                "manifest_sha256":manifest_sha,"dev":eval_dev(run,data["dev"],device),
                "test":evaluate_run(run,test,device),
            }
            write_once(out,scored)
        for record,(example_id,gold) in zip(scored["test"]["per_example"],expected,strict=True):
            if record["id"]!=example_id or record["gold"]!=gold:
                raise ValueError(f"Official Test label mismatch for {key}")
        output[key] = {
            "best_dev_micro_f1":run["best_dev_micro_f1"],"test_micro_f1":scored["test"]["metrics"]["micro_f1"],
            "checkpoint_sha256":run["checkpoint_sha256"],"evidence":scored["dev"],
        }
        print(f"Finished supplemental Dev and Test evaluation for {key}",flush=True)
    assert set(output)=={f"{seed}:{name}" for seed in SEEDS for name in NAMES}
    final = HERE/"results.json"
    payload = {"manifest_sha256":manifest_sha,"results":output}
    if final.exists():
        if load_json(final)!=payload:
            raise ValueError("Final supplemental summary already exists with different results")
    else:
        write_once(final,payload)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("check","smoke","run"))
    args = parser.parse_args()
    os.chdir(ROOT)
    import torch
    import transformers

    data,weight=make_data()
    audit_loss(weight["rho"])
    if args.step=="check":
        return
    device=choose_device(torch,allow_cpu=False)
    if args.step=="smoke":
        cfg=current_config(SEEDS[0],smoke=True)
        sample={split:subset_rows(rows,12,cfg.seed) for split,rows in data.items()}
        for name in CELLS:
            fit(name,sample,cfg,weight["rho"])
        return

    with (HERE/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen,references,formal_dev=plan_checks(weight,torch,transformers,device)
        runs=[]
        for seed in SEEDS:
            cfg=current_config(seed)
            for name in CELLS:
                record,folder=fit(name,data,cfg,weight["rho"])
                runs.append(run_info(name,seed,record,folder,frozen,data))
        result=evaluate(runs,data,device,references,formal_dev)
        print(f"Completed the 2x2 ablation: {result}",flush=True)


if __name__=="__main__":
    main()

