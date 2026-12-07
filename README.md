# Routing aliases in activation dictionaries

Reproduction package for *Shared Center Updates Create Routing Aliases in Activation Dictionaries* by Prathmesh Lagdive, Suraj Damre, Vaibhav Aglave, and Shriyash Shrikant Kurud. This directory can be used as a standalone checkout. See the [experiment overview](OVERVIEW.md) for the mapping to the manuscript, data provenance, and the limits of historical replay.

## Rebuild the figures and tables

From this directory on Linux with Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-report.txt
python reproduce.py report
```

Open `outputs/PAPER.md` for the assembled draft, `outputs/figures/` for six SVGs and five interactive HTML companions, and `outputs/tables/` for Markdown tables and the full numerical summary. `outputs/sources.json` records the origin and SHA-256 of every result used. This build runs locally from the packaged experiment records.

To build a PDF as well, install pdfLaTeX with the LaTeX recommended and extra packages, Latin Modern, librsvg, and Cairo. The generated LaTeX and review PDF are written to `outputs-pdf/pdf/`. The template is the matching repository draft, and the review PDF uses its own pagination.

```bash
python -m pip install -r requirements-pdf.txt
python reproduce.py report --pdf --out outputs-pdf
```

## Rerun the experiments

The experiment code uses CPU float32. Install Python dependencies and a C++17 compiler available as `g++` for the Curveball randomization kernel. Plan for about 8 GB of available memory and 6 GB of free space for a CPU-only install, model and data downloads, activation arrays, and checkpoints. The full default PyTorch installation may require more disk space. The four model/layer cases together take tens of minutes on a typical workstation. Each rerun stores its output in `work/` by default.

```bash
# Optional on Linux. Install the CPU wheel before the experiment requirements.
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

python reproduce.py synthetic
python reproduce.py cross-model
python reproduce.py shuffled
python reproduce.py compare
python reproduce.py report --from-run work --out outputs/rerun
```

`cross-model` downloads the pinned public WikiText and model snapshots on first use. With the inputs cached, add `--offline`. Provide `--dataset-dir /path/to/pinned/shards` to use a local directory of Parquet files. For the original Arrow files, also add `--format arrow`. To run one model or block, pass `--model gpt2`, `--model qwen`, or, for example, `--model qwen --layer 13`. Repeating a command with the same `--work` directory reuses completed stages. Use a fresh `--work` directory for a clean rerun.

`compare` reports numerical differences against the archive and the number of positive paired contrasts. The report command uses available completed reruns and records which remaining tables and figures draw on the archive. The prose in its manuscript draft quotes the original experiment results.

To check the article-window and token hashes without loading model weights, use the extraction entry point directly. Supported studies are `gpt2`, `qwen`, and `shuffled`.

```bash
python src/extract_activations.py qwen --tokens-only --out work/qwen-tokens
```

## Historical controls

The historical fixed-margin null and discovery-tie sensitivity can be recomputed from the included route IDs. For a one-checkpoint run, pass `--condition all --seed 0`.

```bash
python reproduce.py historical-null
```

To rerun the historical router pilot, follow-up, width check, matched-budget study, and full-decoder controls, supply the original training and validation arrays. Add the original checkpoint directory for repaired historical correspondence, checkpoint-based nulls, and the precision check. Use a separate work directory if you want to compare checkpoint-derived nulls with archive-derived nulls.

```bash
python reproduce.py historical --train /path/to/train_acts_l6.npy \
  --val /path/to/val_acts_l6.npy --checkpoints-dir /path/to/stability_runs \
  --work work/historical
```

The original cache extraction cannot be reconstructed from the retained records. The default report uses the archived outputs for these experiments. See [historical input details](OVERVIEW.md#historical-inputs).

## Checks

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests cover discovery/scoring separation, exact discovery ties, matched budgets, Curveball margins, and legacy reconstruction behavior. Generated files under the default `work/` and `outputs/` directories are ignored by Git. The source repositories provide the data and model license terms. Code licensing remains an author decision.
