"""Matched MultiCite classification baseline and auxiliary sentence-selection run.

Both arms classify the complete official five-context split. Only the joint arm
uses sentence labels from the audited, aligned train subset. The classifier
always reads the official input; the auxiliary head reads the audited window
in a separate forward pass through the same SciBERT encoder. This matters:
the official five-context text is often NOT the same as the audited +/-2 window.

Importing this file never downloads a model or starts training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
from pathlib import Path
import random
import re


LABELS = (
    "background", "motivation", "uses", "extends", "similarities",
    "differences", "future_work",
)
SENTENCE_TOKEN = "[SENT]"
CITE_TOKEN = "[CITE]"


@dataclass
class ExperimentConfig:
    official_dir: Path = Path("official_classification_5_context")
    aligned_path: Path = Path("clean_examples.json")
    output_dir: Path = Path("official_joint_runs")
    model_id: str = "allenai/scibert_scivocab_uncased"
    epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_length: int = 512
    learning_rate: float = 2e-5
    auxiliary_weight: float = 0.3
    seed: int = 42
    train_limit: int | None = None
    dev_limit: int | None = None
    allow_cpu_training: bool = False


def label_vector(value: str) -> list[int]:
    selected = set(value.split())
    unknown = selected - set(LABELS)
    if unknown or not selected:
        raise ValueError(f"Invalid intent labels: {value!r}")
    return [int(label in selected) for label in LABELS]


def normalize_citation(text: str) -> str:
    text = text.replace("<cite>", f" {CITE_TOKEN} ").replace("</cite>", f" {CITE_TOKEN} ")
    return re.sub(r"\s+", " ", text).strip()


def load_official_split(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {path}")
    seen = set()
    result = []
    for row in rows:
        item_id = row["id"]
        if item_id in seen:
            raise ValueError(f"Duplicate official ID: {item_id}")
        seen.add(item_id)
        text = row["x"] if isinstance(row["x"], str) else " ".join(row["x"])
        if not text.strip():
            raise ValueError(f"Empty official input: {item_id}")
        label_vector(row["y"])
        result.append({"id": item_id, "text": text, "label": row["y"], "aux": None})
    return result


def load_train_dev(config: ExperimentConfig) -> dict[str, list[dict]]:
    aligned = json.loads(config.aligned_path.read_text(encoding="utf-8"))
    data = {}
    for split in ("train", "dev"):
        rows = load_official_split(config.official_dir / f"{split}.json")
        aligned_by_id = {row["id"]: row for row in aligned[split]}
        if len(aligned_by_id) != len(aligned[split]):
            raise ValueError(f"Duplicate aligned IDs in {split}")
        official_ids = {row["id"] for row in rows}
        if not set(aligned_by_id).issubset(official_ids):
            raise ValueError(f"Aligned {split} contains IDs absent from the official split")
        for row in rows:
            aux = aligned_by_id.get(row["id"])
            if aux is None:
                continue
            if set(aux["label"].split()) != set(row["label"].split()):
                raise ValueError(f"Intent label mismatch: {row['id']}")
            if not (len(aux["window"]) == len(aux["gold_mask"]) <= 5):
                raise ValueError(f"Invalid auxiliary window: {row['id']}")
            if not any(aux["gold_mask"]) or not 0 <= aux["center_slot"] < len(aux["window"]):
                raise ValueError(f"Invalid auxiliary labels: {row['id']}")
            row["aux"] = aux
        data[split] = rows
    train_papers = {row["id"].split("_")[0] for row in data["train"]}
    dev_papers = {row["id"].split("_")[0] for row in data["dev"]}
    if train_papers & dev_papers:
        raise ValueError("Official train/dev paper IDs overlap")
    return data


def summarize_data(data: dict[str, list[dict]]) -> None:
    for split in ("train", "dev"):
        rows = data[split]
        aligned = sum(row["aux"] is not None for row in rows)
        print(f"{split}: official classification={len(rows)}, aligned auxiliary={aligned}")


def choose_device(torch, allow_cpu: bool):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if not allow_cpu:
        raise RuntimeError("No GPU available. On Mac, start Jupyter from ordinary Terminal and check MPS.")
    return torch.device("cpu")


def subset_rows(rows: list[dict], limit: int | None, seed: int) -> list[dict]:
    if limit is None or limit >= len(rows):
        return rows
    if limit <= 0:
        raise ValueError("Limit must be positive")
    indices = sorted(random.Random(seed).sample(range(len(rows)), limit))
    return [rows[i] for i in indices]


def make_collator(tokenizer, max_length: int, include_aux: bool):
    import torch

    sentence_id = tokenizer.convert_tokens_to_ids(SENTENCE_TOKEN)
    cite_id = tokenizer.convert_tokens_to_ids(CITE_TOKEN)
    if sentence_id == tokenizer.unk_token_id or cite_id == tokenizer.unk_token_id:
        raise ValueError("Special tokens were not registered with the tokenizer")

    def collate(rows: list[dict]):
        texts = [normalize_citation(row["text"]) for row in rows]
        class_inputs = tokenizer(
            texts, padding=True, truncation=True, max_length=max_length,
            return_tensors="pt",
        )
        batch = {
            "class_inputs": class_inputs,
            "labels": torch.tensor([label_vector(row["label"]) for row in rows], dtype=torch.float32),
            "aux": None,
        }
        if not include_aux:
            return batch

        candidates = [row["aux"] for row in rows if row["aux"] is not None]
        if not candidates:
            return batch
        aux_texts = []
        for aux in candidates:
            sentences = list(aux["window"])
            sentences[aux["center_slot"]] = aux["citation_marked"]
            aux_texts.append(" ".join(f"{SENTENCE_TOKEN} {normalize_citation(s)}" for s in sentences))
        encoded = tokenizer(
            aux_texts, padding=True, truncation=True, max_length=max_length,
            return_tensors="pt",
        )

        kept_indices, positions, targets, masks, centers = [], [], [], [], []
        for i, aux in enumerate(candidates):
            token_ids = encoded["input_ids"][i].tolist()
            marker_positions = [j for j, token_id in enumerate(token_ids) if token_id == sentence_id]
            gold = [int(flag) for flag in aux["gold_mask"]]
            # A truncated gold sentence or target citation makes supervision unsafe.
            if (not marker_positions or len(marker_positions) <= max(j for j, flag in enumerate(gold) if flag)
                    or len(marker_positions) <= aux["center_slot"] or cite_id not in token_ids):
                continue
            kept_indices.append(i)
            width = len(aux["window"])
            visible = min(len(marker_positions), width)
            positions.append(marker_positions[:visible] + [0] * (5 - visible))
            targets.append(gold[:visible] + [0] * (5 - visible))
            masks.append([True] * visible + [False] * (5 - visible))
            centers.append(aux["center_slot"])
        if kept_indices:
            batch["aux"] = {
                "inputs": {key: value[kept_indices] for key, value in encoded.items()},
                "positions": torch.tensor(positions, dtype=torch.long),
                "targets": torch.tensor(targets, dtype=torch.float32),
                "mask": torch.tensor(masks, dtype=torch.bool),
                "centers": centers,
            }
        return batch

    return collate


def make_loader(rows: list[dict], tokenizer, config: ExperimentConfig,
                shuffle: bool, include_aux: bool):
    from torch.utils.data import DataLoader

    return DataLoader(
        rows, batch_size=config.batch_size, shuffle=shuffle, num_workers=0,
        collate_fn=make_collator(tokenizer, config.max_length, include_aux),
    )


def make_model(model_id: str, vocab_size: int):
    import torch
    from transformers import AutoModel

    class CitationModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_id)
            self.encoder.resize_token_embeddings(vocab_size)
            hidden_size = self.encoder.config.hidden_size
            self.dropout = torch.nn.Dropout(0.1)
            self.intent_head = torch.nn.Linear(hidden_size, len(LABELS))
            self.sentence_head = torch.nn.Linear(hidden_size, 1)

        def classify(self, inputs):
            states = self.encoder(**inputs).last_hidden_state
            return self.intent_head(self.dropout(states[:, 0]))

        def select(self, inputs, positions):
            states = self.encoder(**inputs).last_hidden_state
            width = states.shape[-1]
            sentence_states = states.gather(1, positions.unsqueeze(-1).expand(-1, -1, width))
            return self.sentence_head(self.dropout(sentence_states)).squeeze(-1)

    return CitationModel()


def move_inputs(inputs, device):
    return {key: value.to(device) for key, value in inputs.items()}


def classification_metrics(true_labels: list[list[int]], predicted_labels: list[list[int]]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "strict_accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "micro_f1": float(f1_score(true_labels, predicted_labels, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "per_label_f1": {
            label: float(f1_score([y[i] for y in true_labels], [p[i] for p in predicted_labels],
                                  zero_division=0)) for i, label in enumerate(LABELS)
        },
    }


def evaluate_classification(model, loader, device) -> dict:
    import torch

    model.eval()
    true_labels, predicted_labels = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model.classify(move_inputs(batch["class_inputs"], device))
            true_labels.extend(batch["labels"].int().tolist())
            predicted_labels.extend((torch.sigmoid(logits) >= 0.5).int().cpu().tolist())
    return classification_metrics(true_labels, predicted_labels)


def evaluate_selection(model, loader, device) -> dict:
    """On aligned dev only; cite-only is a same-example heuristic comparator."""
    import torch
    from sklearn.metrics import f1_score

    model.eval()
    truth, model_predictions, cite_only_predictions = [], [], []
    exact = []
    with torch.no_grad():
        for batch in loader:
            aux = batch["aux"]
            if aux is None:
                continue
            logits = model.select(move_inputs(aux["inputs"], device), aux["positions"].to(device))
            predicted = (torch.sigmoid(logits) >= 0.5).int().cpu()
            targets = aux["targets"].int()
            mask = aux["mask"]
            for i in range(len(targets)):
                valid = mask[i]
                gold = targets[i][valid].tolist()
                guess = predicted[i][valid].tolist()
                heuristic = [int(j == aux["centers"][i]) for j in range(len(gold))]
                truth.extend(gold)
                model_predictions.extend(guess)
                cite_only_predictions.extend(heuristic)
                exact.append(int(guess == gold))
    if not truth:
        raise ValueError("No valid aligned development examples for selection evaluation")
    return {
        "evaluated_sentences": len(truth),
        "model_sentence_micro_f1": float(f1_score(truth, model_predictions, zero_division=0)),
        "cite_only_sentence_micro_f1": float(f1_score(truth, cite_only_predictions, zero_division=0)),
        "model_exact_context_accuracy": sum(exact) / len(exact),
    }


def config_json(config: ExperimentConfig) -> dict:
    return {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()}


def train_one(data: dict[str, list[dict]], config: ExperimentConfig, use_aux: bool) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    if use_aux and config.auxiliary_weight <= 0:
        raise ValueError("The joint arm requires auxiliary_weight > 0")
    if config.epochs <= 0 or config.batch_size <= 0 or config.gradient_accumulation_steps <= 0:
        raise ValueError("Epochs, batch size, and accumulation steps must be positive")
    arm = "joint_selection" if use_aux else "classification_only"
    run_dir = config.output_dir / arm
    metrics_path = run_dir / "dev_metrics.json"
    if metrics_path.exists():
        summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        if summary["config"] != config_json(config):
            raise ValueError(f"Existing {metrics_path} has a different config; choose a new output_dir")
        print(f"Reusing completed {arm}: {metrics_path}")
        return summary

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = choose_device(torch, config.allow_cpu_training)
    train_rows = subset_rows(data["train"], config.train_limit, config.seed)
    dev_rows = subset_rows(data["dev"], config.dev_limit, config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    tokenizer.add_special_tokens({"additional_special_tokens": [CITE_TOKEN, SENTENCE_TOKEN]})
    model = make_model(config.model_id, len(tokenizer)).to(device)
    train_loader = make_loader(train_rows, tokenizer, config, shuffle=True, include_aux=use_aux)
    dev_loader = make_loader(dev_rows, tokenizer, config, shuffle=False, include_aux=False)
    aux_dev_loader = make_loader(dev_rows, tokenizer, config, shuffle=False, include_aux=True) if use_aux else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(run_dir / "tokenizer")
    history, best_micro = [], -1.0
    best_metrics = None
    print(f"Training {arm} on {device}; classification={len(train_rows)}, "
          f"aligned={sum(row['aux'] is not None for row in train_rows)}")

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_class_loss, total_aux_loss, aux_batches = 0.0, 0.0, 0
        for index, batch in enumerate(train_loader):
            labels = batch["labels"].to(device)
            class_logits = model.classify(move_inputs(batch["class_inputs"], device))
            class_loss = F.binary_cross_entropy_with_logits(class_logits, labels)
            loss = class_loss
            total_class_loss += class_loss.item()
            aux = batch["aux"]
            if use_aux and aux is not None:
                logits = model.select(move_inputs(aux["inputs"], device), aux["positions"].to(device))
                mask = aux["mask"].to(device)
                element_loss = F.binary_cross_entropy_with_logits(
                    logits, aux["targets"].to(device), reduction="none",
                )
                selection_loss = (element_loss * mask).sum() / mask.sum().clamp_min(1)
                loss = loss + config.auxiliary_weight * selection_loss
                total_aux_loss += selection_loss.item()
                aux_batches += 1
            group_start = (index // config.gradient_accumulation_steps) * config.gradient_accumulation_steps
            group_size = min(config.gradient_accumulation_steps, len(train_loader) - group_start)
            (loss / group_size).backward()
            if ((index + 1) % config.gradient_accumulation_steps == 0
                    or index + 1 == len(train_loader)):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        metrics = evaluate_classification(model, dev_loader, device)
        metrics["epoch"] = epoch
        metrics["train_class_loss"] = total_class_loss / len(train_loader)
        metrics["train_aux_loss"] = total_aux_loss / aux_batches if aux_batches else None
        history.append(metrics)
        print(f"{arm} epoch={epoch}: class_loss={metrics['train_class_loss']:.4f}, "
              f"aux_loss={metrics['train_aux_loss']}, dev_micro_F1={metrics['micro_f1']:.4f}, "
              f"dev_strict={metrics['strict_accuracy']:.4f}")
        if metrics["micro_f1"] > best_micro:
            best_micro = metrics["micro_f1"]
            best_metrics = metrics
            torch.save(model.state_dict(), run_dir / "best_model.pt")

    if use_aux:
        best_state = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(best_state)
        selection = evaluate_selection(model, aux_dev_loader, device)
    else:
        selection = None
    summary = {
        "arm": arm, "config": config_json(config),
        "train_classification_examples": len(train_rows),
        "train_aligned_examples": sum(row["aux"] is not None for row in train_rows),
        "dev_classification_examples": len(dev_rows),
        "best_dev_classification": best_metrics,
        "selection_at_best_classification_epoch": selection,
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def train_pair(data: dict[str, list[dict]], config: ExperimentConfig) -> dict[str, dict]:
    """Run matched baseline and joint model; no official test is opened."""
    baseline = train_one(data, config, use_aux=False)
    joint = train_one(data, config, use_aux=True)
    print("\nMatched official dev classification comparison:")
    for result in (baseline, joint):
        score = result["best_dev_classification"]
        print(f"{result['arm']}: micro-F1={score['micro_f1']:.4f}, "
              f"macro-F1={score['macro_f1']:.4f}, strict={score['strict_accuracy']:.4f}")
    return {"baseline": baseline, "joint": joint}


def evaluate_heldout_test(config: ExperimentConfig) -> dict[str, dict]:
    """Disabled: the frozen protocol evaluates all 15 checkpoints together."""
    raise RuntimeError(
        "The A/B-only test path is disabled. Use evaluate_all_official_test.py "
        "with the frozen plan after checking its SHA-256."
    )
