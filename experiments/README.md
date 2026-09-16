# Paper Experiments

`run_ablation.py` is the portable entrypoint for the six original paper
variants. It imports `src/hara_solution/` relative to this repository,
so it has no dependency on another local project or technical-report folder.

```bash
python experiments/run_ablation.py --train data/train.json --reference experiments/results/camera_ready/reference_metrics.json
```

Optional arguments:

- `--save-predictions`: save per-record predictions under the output directory.
- `--output-dir`: select a local run directory (default `outputs/ablation/`).
- `--variants full knn`: run only selected existing variants.
- `--splits grouped`: run only one protocol.
- `--folds`, `--seed`, `--knn-k`: support controlled explorations.
  Non-paper settings are new runs, not the published protocol.

The reference check applies to the original data and settings. A mismatch
returns a nonzero exit code and marks `results.json` as `reference_mismatch`;
it is not silently accepted as a successful reproduction.

## Camera-Ready Publication Artifacts

| File | Purpose |
|---|---|
| `results/camera_ready/reference_metrics.json` | Original 96 numerical metric values, before adding Macro-F1 |
| `results/camera_ready/results.json` | Aggregate rerun metrics, per-class counts, protocol, and source/data hashes |
| `results/camera_ready/summary.md` | Human-readable tables generated from that result |
| `results/camera_ready/rationale_label_check.json` | String-level label check on the existing submission |

Raw data, fold IDs, LLM caches, and new per-record predictions are not part
of the aggregate result snapshot prepared for publication. Full local run artifacts remain
under the ignored `outputs/ablation/` directory.

See [the protocol](../docs/reproducibility.md) before interpreting local
Macro-F1 as an official score or grouped validation as independent tuning.
