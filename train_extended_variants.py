"""Train proposed MultiCite variants C, D, and B+ on official train/dev.

Each arm starts independently from the same pretrained SciBERT initialization.
The official test split is never read or downloaded by this script.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import random

from official_joint_experiment import (
    CITE_TOKEN,
    SENTENCE_TOKEN,
    ExperimentConfig,
    choose_device,
    evaluate_classification,
    load_train_dev,
    make_loader,
    make_model,
    move_inputs,
)


VARIANTS = {
    "C": {"directory": "offcitation_only", "lambda_all": 0.0, "lambda_off": 0.3},
    "D": {"directory": "combined_selection", "lambda_all": 0.3, "lambda_off": 0.3},
    "Bplus": {"directory": "strong_general_selection", "lambda_all": 0.6, "lambda_off": 0.0},
}


def training_offcitation_counts(rows: list[dict]) -> tuple[int, int]:
    positives = negatives = 0
    for row in rows:
        aux = row["aux"]
        if aux is None:
            continue
        for j, gold in enumerate(aux["gold_mask"]):
            if j == aux["center_slot"]:
                continue
            if gold:
                positives += 1
            else:
                negatives += 1
    return positives, negatives


def selection_losses(logits, targets, valid_mask, centers, rho):
    """Return all-sentence BCE and weighted non-citing-sentence BCE."""
    import torch
    import torch.nn.functional as F

    element = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    all_loss = (element * valid_mask).sum() / valid_mask.sum().clamp_min(1)
    center_positions = torch.as_tensor(centers, device=logits.device).unsqueeze(1)
    positions = torch.arange(logits.shape[1], device=logits.device).unsqueeze(0)
    off_mask = valid_mask & (positions != center_positions)
    if not bool(off_mask.any().item()):
        return all_loss, None
    weights = torch.where(targets > 0.5, rho, 1.0)
    off_weights = weights * off_mask
    off_loss = (element * off_weights).sum() / off_weights.sum().clamp_min(1)
    return all_loss, off_loss


def binary_metrics(truth: list[int], predictions: list[int]) -> dict:
    from sklearn.metrics import precision_recall_fscore_support

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, average="binary", zero_division=0
    )
    tp = sum(a == 1 and b == 1 for a, b in zip(truth, predictions))
    fp = sum(a == 0 and b == 1 for a, b in zip(truth, predictions))
    fn = sum(a == 1 and b == 0 for a, b in zip(truth, predictions))
    return {
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "tp": tp, "fp": fp, "fn": fn,
        "gold_positives": sum(truth), "candidate_sentences": len(truth),
    }


def evaluate_selection(model, loader, device) -> dict:
    """Evaluate all visible aligned dev sentences and the off-citation subset."""
    import torch

    model.eval()
    all_gold, all_pred, cite_only = [], [], []
    off_gold, off_pred = [], []
    exact = []
    evaluated_examples = 0
    with torch.no_grad():
        for batch in loader:
            aux = batch["aux"]
            if aux is None:
                continue
            logits = model.select(move_inputs(aux["inputs"], device), aux["positions"].to(device))
            predicted = (torch.sigmoid(logits) >= 0.5).int().cpu()
            targets = aux["targets"].int()
            for i in range(len(targets)):
                valid = aux["mask"][i]
                center = aux["centers"][i]
                gold = targets[i][valid].tolist()
                guess = predicted[i][valid].tolist()
                exact.append(int(gold == guess))
                evaluated_examples += 1
                for j, (target, pred) in enumerate(zip(gold, guess)):
                    all_gold.append(target)
                    all_pred.append(pred)
                    cite_only.append(int(j == center))
                    if j != center:
                        off_gold.append(target)
                        off_pred.append(pred)
    if not all_gold:
        raise ValueError("No valid aligned development examples for selection evaluation")
    return {
        "evaluated_aligned_examples": evaluated_examples,
        "all_sentences": binary_metrics(all_gold, all_pred),
        "all_sentences_cite_only": binary_metrics(all_gold, cite_only),
        "off_citation": binary_metrics(off_gold, off_pred),
        "off_citation_cite_only": binary_metrics(off_gold, [0] * len(off_gold)),
        "exact_context_accuracy": sum(exact) / len(exact),
    }


def evaluate_offcitation_classification(model, dev_rows, tokenizer, config, device):
    """Classification on dev cases whose gold context has off-citation evidence."""
    subset = [
        row for row in dev_rows if row["aux"] is not None and
        any(gold for j, gold in enumerate(row["aux"]["gold_mask"])
            if j != row["aux"]["center_slot"])
    ]
    loader = make_loader(subset, tokenizer, config, shuffle=False, include_aux=False)
    return {"examples": len(subset), **evaluate_classification(model, loader, device)}


def train_variant(arm, data, config, rho):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    spec = VARIANTS[arm]
    run_dir = config.output_dir / spec["directory"]
    metrics_path = run_dir / "dev_metrics.json"
    saved_config = {
        **{key: str(value) if isinstance(value, Path) else value
           for key, value in asdict(config).items()},
        "variant": arm, "lambda_all": spec["lambda_all"],
        "lambda_off": spec["lambda_off"], "rho": rho,
        "selection_threshold": 0.5,
    }
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        if existing["config"] != saved_config:
            raise ValueError(f"Completed run has different configuration: {metrics_path}")
        if not (run_dir / "best_model.pt").exists():
            raise FileNotFoundError(f"Metrics exist but checkpoint is missing: {run_dir}")
        print(f"Reusing completed {arm}: {metrics_path}", flush=True)
        return existing

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = choose_device(torch, config.allow_cpu_training)
    train_rows, dev_rows = data["train"], data["dev"]
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    tokenizer.add_special_tokens({"additional_special_tokens": [CITE_TOKEN, SENTENCE_TOKEN]})
    model = make_model(config.model_id, len(tokenizer)).to(device)
    train_loader = make_loader(train_rows, tokenizer, config, shuffle=True, include_aux=True)
    dev_loader = make_loader(dev_rows, tokenizer, config, shuffle=False, include_aux=False)
    aux_dev_loader = make_loader(dev_rows, tokenizer, config, shuffle=False, include_aux=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(run_dir / "tokenizer")
    history, best_micro, best_metrics = [], -1.0, None
    print(f"Training {arm} on {device}: classification={len(train_rows)}, "
          f"aligned={sum(row['aux'] is not None for row in train_rows)}, "
          f"lambda_all={spec['lambda_all']}, lambda_off={spec['lambda_off']}, "
          f"rho={rho:.6f}", flush=True)

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sum_class = sum_all = sum_off = 0.0
        all_batches = off_batches = 0
        for index, batch in enumerate(train_loader):
            labels = batch["labels"].to(device)
            class_logits = model.classify(move_inputs(batch["class_inputs"], device))
            class_loss = F.binary_cross_entropy_with_logits(class_logits, labels)
            loss = class_loss
            sum_class += class_loss.item()
            aux = batch["aux"]
            if aux is not None:
                logits = model.select(move_inputs(aux["inputs"], device), aux["positions"].to(device))
                targets = aux["targets"].to(device)
                mask = aux["mask"].to(device)
                all_loss, off_loss = selection_losses(logits, targets, mask, aux["centers"], rho)
                if spec["lambda_all"]:
                    loss = loss + spec["lambda_all"] * all_loss
                    sum_all += all_loss.item()
                    all_batches += 1
                if spec["lambda_off"] and off_loss is not None:
                    loss = loss + spec["lambda_off"] * off_loss
                    sum_off += off_loss.item()
                    off_batches += 1
            group_start = (index // config.gradient_accumulation_steps) * config.gradient_accumulation_steps
            group_size = min(config.gradient_accumulation_steps, len(train_loader) - group_start)
            (loss / group_size).backward()
            if ((index + 1) % config.gradient_accumulation_steps == 0
                    or index + 1 == len(train_loader)):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        metrics = evaluate_classification(model, dev_loader, device)
        metrics["epoch"] = epoch
        metrics["train_class_loss"] = sum_class / len(train_loader)
        metrics["train_all_selection_loss"] = sum_all / all_batches if all_batches else None
        metrics["train_off_selection_loss"] = sum_off / off_batches if off_batches else None
        history.append(metrics)
        print(f"{arm} epoch={epoch}: class_loss={metrics['train_class_loss']:.4f}, "
              f"all_loss={metrics['train_all_selection_loss']}, "
              f"off_loss={metrics['train_off_selection_loss']}, "
              f"dev_micro_F1={metrics['micro_f1']:.4f}, "
              f"dev_strict={metrics['strict_accuracy']:.4f}", flush=True)
        if metrics["micro_f1"] > best_micro:
            best_micro = metrics["micro_f1"]
            best_metrics = metrics
            torch.save(model.state_dict(), run_dir / "best_model.pt")

    best_state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    summary = {
        "arm": arm, "config": saved_config,
        "train_classification_examples": len(train_rows),
        "train_aligned_examples": sum(row["aux"] is not None for row in train_rows),
        "dev_classification_examples": len(dev_rows),
        "best_dev_classification": best_metrics,
        "offcitation_dev_classification_at_best_epoch": evaluate_offcitation_classification(
            model, dev_rows, tokenizer, config, device
        ),
        "selection_at_best_classification_epoch": evaluate_selection(model, aux_dev_loader, device),
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    del model, optimizer
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=[*VARIANTS, "all"], default="all")
    args = parser.parse_args()
    config = ExperimentConfig()
    data = load_train_dev(config)
    if len(data["train"]) != 5491 or len(data["dev"]) != 2447:
        raise ValueError("Official train/dev counts differ from the proposal")
    positives, negatives = training_offcitation_counts(data["train"])
    if (positives, negatives) != (783, 19134):
        raise ValueError(f"Off-citation counts changed: {(positives, negatives)}")
    rho = min(5.0, (negatives / positives) ** 0.5)
    arms = list(VARIANTS) if args.arm == "all" else [args.arm]
    for arm in arms:
        result = train_variant(arm, data, config, rho)
        classification = result["best_dev_classification"]
        selection = result["selection_at_best_classification_epoch"]["off_citation"]
        print(f"{arm} best dev: class micro-F1={classification['micro_f1']:.4f}, "
              f"off recall={selection['recall']:.4f}, off F1={selection['f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
