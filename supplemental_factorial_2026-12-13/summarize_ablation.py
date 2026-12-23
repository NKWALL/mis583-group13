"""Verify and summarize the supplemental MultiCite factorial experiment."""

from __future__ import annotations

from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
FORMAL = HERE.parent / "final_rerun_2026-12-13"
CELLS = ("B", "B weighted", "C unweighted", "C")
SEEDS = (42, 43, 44)
METRICS = {
    "dev": "Dev intent micro-F1",
    "test": "Test intent micro-F1",
    "recall": "Dev evidence Recall@0.5",
    "ap": "Dev evidence AP",
    "fp": "Dev false positives@0.5",
    "precision": "Dev evidence Precision@0.5",
    "f1": "Dev evidence F1@0.5",
    "budget": "Dev evidence recall at 365 selections",
}
CONTRASTS = {
    "加權效果，所有句子": {"B weighted": 1, "B": -1},
    "加權效果，只看引用句外": {"C": 1, "C unweighted": -1},
    "範圍效果，不加權": {"C unweighted": 1, "B": -1},
    "範圍效果，加權": {"C": 1, "B weighted": -1},
    "交互作用，兩種範圍的加權效果差": {"C": 1, "C unweighted": -1, "B weighted": -1, "B": 1},
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evaluate_test(run, official_labels, frozen_threshold):
    pairs = [(row["id"], row["gold"]) for row in run["per_example"]]
    require(pairs == official_labels, "Official Test IDs/labels mismatch")
    tp = fp = fn = 0
    for row in run["per_example"]:
        probabilities = row["probabilities"]
        require(
            len(probabilities) == 7 and all(isfinite(p) and 0 <= p <= 1 for p in probabilities),
            "Invalid Test probabilities",
        )
        predicted = [int(p >= frozen_threshold) for p in probabilities]
        require(predicted == row["predicted"], "Test threshold mismatch")
        for g, p in zip(row["gold"], predicted, strict=True):
            tp += g and p
            fp += not g and p
            fn += g and not p
    return 2 * tp / (2 * tp + fp + fn)


def collect():
    manifest_path = HERE / "manifest.json"
    manifest = read(manifest_path)
    result = read(HERE / "results.json")
    manifest_sha = sha(manifest_path)
    require(result["manifest_sha256"] == manifest_sha, "Supplemental manifest checksum mismatch")
    require(tuple(manifest["seeds"]) == SEEDS, "Supplemental seeds mismatch")
    for name, expected in manifest["source_sha256"].items():
        require(sha(HERE / name) == expected, f"Supplemental code checksum mismatch for {name}")
    formal_test_path = FORMAL / "test_results.json"
    formal_dev_path = FORMAL / "dev_diagnostics.json"
    require(sha(formal_test_path) == manifest["formal_run"]["test_results_sha256"], "Formal Test results changed")
    require(sha(formal_dev_path) == manifest["formal_run"]["dev_diagnostics_sha256"], "Formal Dev results changed")
    official = read(formal_test_path)
    formal_dev = read(formal_dev_path)["runs"]
    require(official["test_sha256"] == manifest["official_test_sha256"], "Official Test checksum mismatch")
    require(official["classification_threshold"] == manifest["threshold"] == 0.5, "Threshold mismatch")
    official_labels = [(row["id"], row["gold"]) for row in official["runs"][0]["per_example"]]
    require(len(official_labels) == len({i for i, _ in official_labels}) == 3313, "Expected unique official Test IDs")
    official_runs = {(r["seed"], r["arm"]): r for r in official["runs"]}
    result = result["results"]
    require(set(result) == {f"{seed}:{arm}" for seed in SEEDS for arm in CELLS}, "Expected all 12 cell/seed results")

    data = {arm: {} for arm in CELLS}
    for arm in CELLS:
        for seed in SEEDS:
            key = f"{seed}:{arm}"
            rec = result[key]
            evidence = rec["evidence"]
            if arm in ("B", "C"):
                test = official_runs[seed, arm]
                require(evidence == formal_dev[key]["evidence"], f"Formal Dev result mismatch for {key}")
                require(rec["checkpoint_sha256"] == formal_dev[key]["checkpoint_sha256"], f"Formal Dev checkpoint mismatch for {key}")
            else:
                saved = read(HERE / "evaluations" / f"{seed}_{arm.replace(' ', '_')}.json")
                require(saved["manifest_sha256"] == manifest_sha, f"Evaluation manifest mismatch for {key}")
                require(evidence == saved["dev"], f"Supplemental Dev result mismatch for {key}")
                test = saved["test"]
                require(test["saved_training_config"] == manifest["configs"][key], f"Training configuration mismatch for {key}")
            require(test["seed"] == seed and test["arm"] == arm, f"Evaluation run mismatch for {key}")
            require(test["checkpoint_sha256"] == rec["checkpoint_sha256"], f"Test checkpoint mismatch for {key}")
            recomputed = evaluate_test(test, official_labels, manifest["threshold"])
            require(isclose(recomputed, test["metrics"]["micro_f1"], abs_tol=1e-12), f"Stored Test F1 mismatch for {key}")
            require(isclose(recomputed, rec["test_micro_f1"], abs_tol=1e-12), f"Aggregate Test F1 mismatch for {key}")
            require(test["best_dev_micro_f1"] == rec["best_dev_micro_f1"], f"Dev selection mismatch for {key}")
            require(
                (evidence["evaluated_examples"], evidence["candidate_sentences"], evidence["gold_positives"])
                == (2285, 9110, 365),
                f"Evidence universe mismatch for {key}",
            )
            tp, fp = evidence["tp_at_0_5"], evidence["fp_at_0_5"]
            rates = {"recall": tp / 365, "precision": tp / max(1, tp + fp), "f1": 2 * tp / (365 + tp + fp)}
            for metric, value in rates.items():
                require(isclose(value, evidence[metric], abs_tol=1e-12), f"Dev {metric} mismatch for {key}")
            data[arm][seed] = {
                "test": recomputed,
                "dev": rec["best_dev_micro_f1"],
                **rates,
                "ap": evidence["average_precision"],
                "fp": fp,
                "budget": evidence["recall_at_365_predictions"],
            }
    return data


def across_seeds(data, arm, metric):
    return [data[arm][seed][metric] for seed in SEEDS]


def paired(data, coefficients, metric):
    return [sum(sign * data[arm][seed][metric] for arm, sign in coefficients.items()) for seed in SEEDS]


def summary_tables(data):
    lines = [
        "## 四組結果",
        "",
        "F1、Recall、AP 與 Precision 以 0–1 表示。表中為三個 seeds 的平均，Dev／Test 分類另附樣本標準差。",
        "",
        "| 組別 | Dev 分類 micro-F1 | Test 分類 micro-F1 | Dev evidence Recall@0.5 | AP | FP@0.5 | Precision@0.5 | F1@0.5 | Top-365 recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in CELLS:
        summary = []
        for key in METRICS:
            values = across_seeds(data, arm, key)
            if key in ("test", "dev"):
                summary.append(f"{mean(values):.4f} ± {stdev(values):.4f}")
            else:
                summary.append(f"{mean(values):.4f}" if key != "fp" else f"{mean(values):.1f}")
        lines.append("| " + " | ".join([arm, *summary]) + " |")
    lines.extend([
        "", "## 同 seed 配對差異", "",
        "正數表示對比中的前者較高。FP 為誤選句數，正數表示多誤選。交互作用是兩種選句範圍的加權差異之差。",
        "",
        "| 對照 | 指標 | Seed 42 | Seed 43 | Seed 44 | 平均差 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for label, contrast in CONTRASTS.items():
        for key in ("test", "recall", "ap", "fp", "budget"):
            delta = paired(data, contrast, key)
            decimals = 1 if key == "fp" else 4
            columns = [label, METRICS[key], *(f"{value:+.{decimals}f}" for value in [*delta, mean(delta)])]
            lines.append("| " + " | ".join(columns) + " |")
    return "\n".join(lines) + "\n"


def main():
    data = collect()
    tables = summary_tables(data)
    (HERE / "verified_tables.md").write_text(tables)
    print(tables)


if __name__ == "__main__":
    main()

