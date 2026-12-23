"""Dev-only analyses for the final MultiCite checkpoints."""

from __future__ import annotations

import gc
import json
from pathlib import Path

from transformers import AutoTokenizer
import torch

from compare_mirrored_adjacent_deletion_dev import mirrored_examples
from diagnose_offcitation_signal import audit as check_evidence_availability
from evaluate_all_official_test import sha256
from evaluate_offcitation_subgroup_multiseed import has_offcitation_evidence
from evaluate_selection_ranking import evaluate as evaluate_ranking
from official_joint_experiment import LABELS, evaluate_classification, make_loader, make_model, move_inputs
from train_extended_variants import training_offcitation_counts

HERE = Path(__file__).resolve().parent


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def classify(model, loader, device):
    labels = []
    with torch.inference_mode():
        for batch in loader:
            pred = torch.sigmoid(model.classify(move_inputs(batch["class_inputs"],device))).cpu()
            labels.extend([label for label, score in zip(LABELS, row) if score >= 0.5] for row in pred)
    return labels


def select(model, loader, device):
    scores = []
    with torch.inference_mode():
        for batch in loader:
            aux = batch["aux"]
            if aux is None or aux["mask"].shape[0] != batch["labels"].shape[0]:
                raise ValueError("A qualitative evidence sentence window was truncated")
            logits=model.select(move_inputs(aux["inputs"],device),aux["positions"].to(device))
            scores.extend(torch.sigmoid(logits).cpu().tolist())
    return scores


def pick_examples(cases, subgroup):
    assert cases["A"]["ids"] == cases["C"]["ids"] == [row["id"] for row in subgroup]
    hits, misses = [], []
    for i, row in enumerate(subgroup):
        gold = set(row["label"].split())
        a, c = (set(cases[arm]["labels"][i]) for arm in ("A","C"))
        aux = row["aux"]
        probabilities = cases["C"]["evidence_probs"][i]
        evidence=[
            {"sentence":s, "gold":g, "score":p, "selected":p>=0.5}
            for j,(s,g,p) in enumerate(zip(aux["window"],aux["gold_mask"],probabilities))
            if j!=aux["center_slot"]
        ]
        example = {
            "id":row["id"], "gold_labels":sorted(gold), "A":sorted(a), "C":sorted(c),
            "sentences":evidence,
        }
        if a!=gold and c==gold and any(e["gold"] and e["selected"] for e in evidence):
            hits.append(example)
        if a==gold and c!=gold and any(not e["gold"] and e["selected"] for e in evidence):
            misses.append(example)
    hit = min(hits,key=lambda x:(len(x["gold_labels"]),sum(e["selected"] for e in x["sentences"]),x["id"]),default=None)
    miss = min(misses,key=lambda x:(
        not (set(x["gold_labels"]) < set(x["C"])),
        any(e["gold"] and e["selected"] for e in x["sentences"]),
        len(x["gold_labels"]),
        x["id"],
    ),default=None)
    return {"seed":42, "success":hit, "failure":miss}


def run_diagnostics(runs, data, device):
    from official_joint_experiment import ExperimentConfig

    dev = data["dev"]
    aligned = sum(r["aux"] is not None for r in dev)
    pos, neg = training_offcitation_counts(dev)
    expected = (aligned, pos+neg, pos)
    subgroup = [r for r in dev if has_offcitation_evidence(r)]
    panels=mirrored_examples(dev,expected_size=None)
    if not subgroup or not panels[0]:
        raise ValueError("Corrected Dev has no evidence subgroup or matched deletion panel")

    path=HERE/"dev_diagnostics.json"
    case_path=HERE/"case_predictions.json"
    manifest={
        "training_manifest_sha256":sha256(HERE/"manifest.json"),
        "diagnostics_sha256":sha256(Path(__file__)),
        "mirror_helper_sha256":sha256(Path(mirrored_examples.__code__.co_filename)),
        "ranking_helper_sha256":sha256(Path(evaluate_ranking.__code__.co_filename)),
    }
    if path.exists():
        output=json.loads(path.read_text())
        if output["manifest"]!=manifest:
            raise ValueError("Dev diagnostics belong to another source or run")
    else:
        output={
            "manifest":manifest, "scope":"official Dev",
            "aligned_dev":aligned, "gold_offcitation":pos, "offcitation_candidates":pos+neg,
            "subgroup_size":len(subgroup),
            "matched_deletion_ids":[row["id"] for row in panels[0]],
            "evidence_availability":{split:check_evidence_availability(rows) for split,rows in data.items()},
            "runs":{},
        }
    cases = json.loads(case_path.read_text()) if case_path.exists() else {}
    for run in runs:
        arm,seed=run["arm"],run["seed"]
        key=f"{seed}:{arm}"
        if key in output["runs"]:
            if output["runs"][key]["checkpoint_sha256"]!=run["checkpoint_sha256"]:
                raise ValueError(f"Dev results belong to another checkpoint for {key}")
            continue
        folder=run["run_dir"]
        conf=ExperimentConfig(seed=seed,output_dir=folder.parent)
        tokenizer=AutoTokenizer.from_pretrained(folder/"tokenizer",local_files_only=True)
        model=make_model(conf.model_id,len(tokenizer)).to(device)
        state=torch.load(folder/"best_model.pt",map_location=device,weights_only=True)
        model.load_state_dict(state,strict=True)
        model.eval()

        subgroup_loader=make_loader(subgroup,tokenizer,conf,False,False)
        result={
            "checkpoint_sha256":run["checkpoint_sha256"],
            "subgroup_micro_f1":evaluate_classification(model,subgroup_loader,device)["micro_f1"],
        }
        if arm!="A":
            rank=evaluate_ranking(model,make_loader(dev,tokenizer,conf,False,True),device,expected_counts=expected)
            tp,fp=rank["tp_at_0_5"],rank["fp_at_0_5"]
            result["evidence"]={
                **rank,"precision":tp/max(tp+fp,1),"recall":tp/pos,"f1":2*tp/(pos+tp+fp),
            }
        if arm in ("A","C"):
            deletion={
                name:evaluate_classification(model,make_loader(rows,tokenizer,conf,False,False),device)["micro_f1"]
                for name,rows in zip(("original","gold_removed","nongold_removed"),panels)
            }
            result["deletion"]={**deletion,"gold_minus_nongold":deletion["gold_removed"]-deletion["nongold_removed"]}
            if seed==42:
                cases[arm]={
                    "ids":[r["id"] for r in subgroup],"labels":classify(model,subgroup_loader,device),
                    "checkpoint_sha256":run["checkpoint_sha256"],
                }
                if arm=="C":
                    cases[arm]["evidence_probs"]=select(
                        model,make_loader(subgroup,tokenizer,conf,False,True),device
                    )
                save(case_path,cases)

        output["runs"][key]=result
        save(path,output)
        print(f"Finished Dev diagnostics for {key}",flush=True)
        del model,state
        gc.collect()
        if device.type=="mps":
            torch.mps.empty_cache()
        else:
            torch.cuda.empty_cache()
    for arm in ("A","C"):
        expected_sha=next(run["checkpoint_sha256"] for run in runs if run["arm"]==arm and run["seed"]==42)
        if cases[arm]["checkpoint_sha256"]!=expected_sha:
            raise ValueError(f"Qualitative results came from another checkpoint for {arm}")
    output["examples"]=pick_examples(cases,subgroup)
    save(path,output)
    return output

