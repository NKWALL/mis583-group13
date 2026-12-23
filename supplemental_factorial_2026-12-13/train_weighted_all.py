"""Train the all-sentence, off-citation-positive-weighted control."""

from __future__ import annotations

import gc
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from official_joint_experiment import (
    CITE_TOKEN, SENTENCE_TOKEN, choose_device, config_json, evaluate_classification,
    make_loader, make_model, move_inputs,
)
from train_extended_variants import evaluate_selection

NAME = "B_weighted"


def weighted_all_sentences(logits, targets, valid, centers, rho):
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    columns = torch.arange(logits.shape[1], device=logits.device)
    center = torch.as_tensor(centers, device=logits.device).unsqueeze(1)
    off_positive = (targets > 0.5) & (columns != center)
    weights = torch.where(off_positive, rho, 1.0) * valid
    return (loss * weights).sum() / weights.sum().clamp_min(1)


def configuration(config, rho):
    return {
        **config_json(config),
        "variant": NAME, "lambda_all": config.auxiliary_weight, "lambda_off": 0.0,
        "rho": rho, "weight_scope": "off_citation_positive_only", "selection_threshold": 0.5,
    }


def train(data, config, rho):
    directory = config.output_dir / NAME
    complete = directory / "dev_metrics.json"
    params = configuration(config, rho)
    if complete.exists():
        result = json.loads(complete.read_text(encoding="utf-8"))
        if result["config"] != params or not (directory / "best_model.pt").exists():
            raise ValueError("Existing B-weighted run has different settings or no checkpoint")
        return result

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = choose_device(torch, config.allow_cpu_training)
    tokenizer = AutoTokenizer.from_pretrained(config.model_id, local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": [CITE_TOKEN, SENTENCE_TOKEN]})
    model = make_model(config.model_id, len(tokenizer)).to(device)
    train_rows, dev_rows = data["train"], data["dev"]
    train_loader = make_loader(train_rows, tokenizer, config, True, True)
    dev_classification = make_loader(dev_rows, tokenizer, config, False, False)
    dev_selection = make_loader(dev_rows, tokenizer, config, False, True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(directory / "tokenizer")
    history = []
    best = None
    weight = config.auxiliary_weight
    accumulation = config.gradient_accumulation_steps

    print(f"Training {NAME} on {device}; classification={len(train_rows)}, "
          f"aligned={sum(row['aux'] is not None for row in train_rows)}, "
          f"lambda={weight}, rho={rho:.12f}", flush=True)
    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        class_sum = selection_sum = 0.0
        selection_batches = 0
        for i, batch in enumerate(train_loader):
            labels = batch["labels"].to(device)
            logits = model.classify(move_inputs(batch["class_inputs"], device))
            class_loss = F.binary_cross_entropy_with_logits(logits, labels)
            class_sum += class_loss.item()
            loss = class_loss
            aux = batch["aux"]
            if aux is not None:
                scores = model.select(move_inputs(aux["inputs"], device), aux["positions"].to(device))
                selected_loss = weighted_all_sentences(
                    scores, aux["targets"].to(device), aux["mask"].to(device), aux["centers"], rho
                )
                selection_sum += selected_loss.item()
                selection_batches += 1
                loss = loss + weight * selected_loss

            first = (i // accumulation) * accumulation
            divisor = min(accumulation, len(train_loader) - first)
            (loss / divisor).backward()
            if (i + 1) % accumulation == 0 or i + 1 == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        record = evaluate_classification(model, dev_classification, device)
        record.update(
            epoch=epoch, train_class_loss=class_sum / len(train_loader),
            train_aux_loss=selection_sum / selection_batches if selection_batches else None,
        )
        history.append(record)
        if best is None or record["micro_f1"] > best["micro_f1"]:
            best = record
            torch.save(model.state_dict(), directory / "best_model.pt")
        print(f"{NAME} epoch={epoch}: class_loss={record['train_class_loss']:.4f}, "
              f"aux_loss={record['train_aux_loss']}, dev_micro_F1={record['micro_f1']:.4f}", flush=True)

    model.load_state_dict(torch.load(directory / "best_model.pt", map_location=device, weights_only=True))
    result = {
        "arm": NAME, "config": params, "train_classification_examples": len(train_rows),
        "dev_classification_examples": len(dev_rows),
        "train_aligned_examples": sum(row["aux"] is not None for row in train_rows),
        "best_dev_classification": best, "history": history,
        "selection_at_best_classification_epoch": evaluate_selection(model, dev_selection, device),
    }
    draft = complete.with_suffix(".tmp")
    draft.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    draft.replace(complete)
    del model, optimizer
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return result

