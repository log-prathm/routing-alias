# Experiment overview

The package follows the attached routing-alias manuscript. It uses the matching archived Markdown draft, frozen results, and the experiment implementations from the research repository. Later sparse-autoencoder studies are outside this manuscript’s scope.

| Manuscript location | Experiment | Entry point and inputs |
| --- | --- | --- |
| §5.1, Figure 1, Table 3, Appendix A | Document-contained GPT-2 blocks 6 and 8 and Qwen2.5-0.5B blocks 13 and 17. Eight arms, five seeds per setting, 160 total runs | `cross-model` downloads pinned public inputs and regenerates activations, routes, tie-averaged sibling IoUs and 3,960 null randomizations |
| §5.2, Figure 2, Table 4 | Historical GPT-2 correspondence and reconstruction | Archived metrics, or `historical --val … --checkpoints-dir …` using six saved checkpoints and the original validation cache |
| §5.3, Figure 3, Table 5 | Historical pilot, follow-up and width check | Archived trajectories, or `historical --train … --val …` |
| §5.4 | Shared-target contraction | Analytic diagnostic in `src/run_routing_mechanism.py`, included in the synthetic rerun and tested in `tests/` |
| §5.5, Figure 4, Table 6 | Synthetic controls with four routing multiplicities and three seeds | `synthetic` generates all inputs and reruns 48 trajectories |
| §5.6, Figure 5, Table 7 | Earlier WikiText extraction using shuffled rows with BOS prefixes | `shuffled` regenerates GPT-2 block 6 and 8 activations and trains all four natural rules |
| §5.7, Table 8 | Reduced-width decoder study and QR compensation audit | Archived metrics and `historical --train … --val …` |
| §5.8, Figure 6 left, Table 9 | Historical matched-budget controls | Archived metrics and `historical --train … --val …` |
| §5.9, Figure 6 right, Table 10 | Historical occupancy-conditioned null | `historical-null` reruns 594 randomizations from archived incidence |
| §5.10 | Historical float32/float64 and discovery-tie sensitivity | Archived audit metrics, `historical-null` for discovery ties, and `historical --val … --checkpoints-dir …` for precision |
| Appendices B–C | Source identity, model revisions, and article selections | `data/inputs/sources.json`, per-model manifests, and [the selection supplement](manuscript/DATA_SELECTION.md) |

## Public inputs

The default public dataset is Salesforce WikiText `wikitext-103-raw-v1` at commit `b08601e04326c79dfdd32d625aee71d232d685c3`. Its Parquet shards were verified in the research repository against all ordered raw text rows in the original Arrow cache. The extractor checks the exact shard SHA-256 before reading. [Pinned WikiText files](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)

GPT-2 uses revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` and Qwen2.5-0.5B uses `060db6499f32faf8b98477b0a26969ef7d8b9987`. Both use base-model tokenization and float32 transformer-block outputs before final normalization. The primary extractor reconstructs the frozen article selection from Appendix C, verifies source-row boundaries and article hashes, and checks each token, document ID, offset, and position array against the archived SHA-256. It uses complete 128-token windows within individual articles. The earlier shuffled-row stage reproduces the recorded randomization and BOS policy and checks its token and source-row arrays. [GPT-2 revision](https://huggingface.co/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e), [Qwen revision](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)

The main layer runs train on 65,536 rows, discover on 8,192 validation rows, and score on 8,192 test rows. Scale and shared variance come from training rows. The matched arms preserve the per-center count and weight multiset. The primary evaluation freezes every exact discovery-IoU maximizer, averages tied candidates' held-out scores, and weights by all source firing mass. The null preserves row and column degrees while repeating the same discovery and scoring. See the [frozen cross-model protocol](data/inputs/cross_model_protocol.md).

## Historical inputs

The original cache contains `(10000000, 768)` training activations and `(300000, 768)` validation activations. Its source-document mapping and extraction command were unavailable. The original arrays and full model checkpoints are author-supplied inputs for `historical`. The six expected filenames and digests are in [historical_checkpoints.json](data/inputs/historical_checkpoints.json). The earlier selection prefix ends at row 114,688. The repair discovers on `[120000, 200000)` and scores on `[200000, 300000)`.

The [route bundle](data/inputs/historical_routes/) contains the sorted eight selected feature IDs per row for each saved checkpoint on those evaluation slices. It supports null and exact-tie reanalysis using a small derived input. It carries no text, token IDs, or activation vectors. Its manifest records both the packaged archive hashes and the original array hashes. The decoder metrics and historical cross-run partition scores still derive from the archived results unless the original inputs are supplied. See the [historical null protocol](data/inputs/historical_matched_protocol.md).

## Files and numerical environment

- `reproduce.py` runs each experiment and assembles a report with a source inventory.
- `src/` contains the relevant experiment, evaluation, extraction, and rendering code. `src/gsd_historical/` preserves the original decoder behavior, including uncompensated QR during training.
- `data/reference/` contains saved per-seed experiment results and audit summaries. The archive manifest records their SHA-256 and the pre-packaging file digests. Workstation-specific absolute paths were removed from the packaged records.
- `data/inputs/` contains pinned public source information, selected article records, and the historical incidence inputs.
- `manuscript/` contains the matching working draft and article supplement. The submitted LaTeX layout is unavailable in the research repository. The optional PDF command typesets the draft with regenerated tables and figures.
- `requirements-report.txt` is the offline reporting environment. `requirements.txt` adds experiment packages. `requirements-pdf.txt` adds the Markdown parser for LaTeX conversion. Python 3.11 was used for verification.

The submission records PyTorch `2.13.0+cu130`, Transformers `5.15.0`, and NumPy `2.4.6`. The package was checked with PyTorch `2.14.0+cu130` on CPU. The public token and window arrays are verified byte-for-byte. Activation-byte matches are reported separately, since numeric changes can affect near ties and learned trajectories. Compare rerun values with the archived estimates using `compare`. Seed ranges are descriptive and the null is a conditional fixed-margin reference.

## Release verification

A standalone copy of this directory built the report and passed all 22 unit tests. The archived build reproduced all six SVGs byte-for-byte, every field in the original result-table JSON, and all 162 article-selection rows. The optional LaTeX review PDF compiled and was checked visually.

Fresh public extraction reproduced all 33 token and window-metadata arrays and all 18 activation arrays byte-for-byte on the tested CPU setup. All 160 cross-model endpoints, paired statistics, and 3,960 null randomizations matched the archive exactly. The 48 synthetic runs and the 24 shuffled-row runs reproduced the archived run and pairwise statistics. All six historical nulls reproduced their 594 archived randomizations exactly. Their tie bounds matched to within `1e-12`. The historical decoder training, checkpoint reload, and repaired cross-fit code paths were smoke-tested on generated activations. Replay on the original historical activation cache requires the author-supplied arrays.
