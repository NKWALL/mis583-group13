# MIS583 Group 13 — MultiCite Source Code

Huang Jun Ming and Wang Sin Chun

This archive accompanies the final report on using off-citation evidence selection to train SciBERT for citation intent classification. It contains the code used for the corrected main experiment and the supplemental 2 × 2 ablation.

- `final_rerun_2026-12-13/prepare_data.py` constructs the sentence-selection labels from official MultiCite files.
- `final_rerun_2026-12-13/run_final.py` trains A, B, C, D and B+ with seeds 42, 43 and 44, selects checkpoints on Dev and evaluates classification on Test.
- `final_rerun_2026-12-13/final_dev_diagnostics.py` evaluates evidence selection and ranking, the evidence-bearing subset, matched sentence deletion, and illustrative cases.
- `supplemental_factorial_2026-12-13/run_ablation.py` trains B weighted and C unweighted and compares them with B and C from the main experiment. `summarize_ablation.py` verifies and tabulates the results.
- The Python modules in the archive root and in `alignment_rerun/` supply shared data, model, loss and evaluation functions. Use the entry points above to run the final experiments.

## Environment and data

Run the commands from the extracted archive's top-level folder. The reported experiments used Python 3.11 and Apple MPS. The full training scripts require a GPU (MPS or CUDA). Use the same device and software environment for both experiments. A new run produces new checkpoints and may yield different scores. Trained checkpoints and dataset copies are separate from this source archive.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python download_official_multicite.py --include-test
mkdir -p alignment_rerun/sources
data_url=https://raw.githubusercontent.com/allenai/multicite/master/data
curl -fL "$data_url/full-v20210918.json" -o alignment_rerun/sources/full.json
for split in train dev; do
  curl -fL "$data_url/classification_1_context/$split.json" -o "alignment_rerun/sources/one_$split.json"
  curl -fL "$data_url/classification_gold_context/$split.json" -o "alignment_rerun/sources/gold_$split.json"
done
shasum -a 256 -c official_data_sha256.txt
```

Data credit: [MultiCite official dataset and code](https://github.com/allenai/multicite). The training scripts load [SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased) through Transformers.

## Run order

```bash
python final_rerun_2026-12-13/prepare_data.py
python final_rerun_2026-12-13/run_final.py check
python supplemental_factorial_2026-12-13/run_ablation.py check

python final_rerun_2026-12-13/run_final.py run
python supplemental_factorial_2026-12-13/run_ablation.py run
python supplemental_factorial_2026-12-13/summarize_ablation.py
```

The checks verify data alignment, the Train-derived weight (approximately 4.545445), and the definitions of the two supplemental losses. The main result summary is `final_rerun_2026-12-13/results.md`. The supplemental summary is `supplemental_factorial_2026-12-13/verified_tables.md`.
