# Camera-Ready Update

Prepared on 2026-09-16. This is a source/manuscript preparation update,
not a claim that a new GitHub release or conference submission was made.

## Manuscript

- Added Mengxuan Ge, Nijia Han, and Shuihua Wang, with
  Xi'an Jiaotong-Liverpool University as the shared affiliation.
- Corrected the gap-to-method sentence and removed run-in paragraph headings.
- Matched rationale retrieval to the separate case/reflection/rule selection
  implemented in the repository.
- Added local per-field Macro-F1 to Table 1 and mean Macro-F1 to Table 6.
- Corrected ablation arithmetic and described the comparisons as independent,
  not additive contributions.
- Corrected the ordinal/categorical FTTI accuracy-versus-MAE tradeoff.
- Clarified seeds, empirical calibration rules, and retained dependencies.
- Documented development-selection bias and incomplete semantic verification.
- Preserved the reported official scores and existing ablation values.

The complete-system mean Macro-F1 is 75.25% for random rows and 73.82% for
grouped inputs. S=0, C=`/`, and C=3 have zero F1 under both protocols.
On random rows, disabling calibration gives 75.26%, marginally above the
full system's 75.25%; the text does not claim uniform improvement.

The corrected grouped full-system comparisons are:

| Compared with | Mean accuracy improvement (points) | FTTI MAE reduction |
|---|---:|---:|
| kNN | 16.60 | 132.25 |
| Shared weights | 2.83 | 41.81 |
| Disabled calibration | 1.43 | 23.00 |

The chair identified general concerns about handcrafted parameters, metric
alignment, semantic verification, and numerical consistency. The exact
arithmetic corrections above and the local Macro-F1 supplement are our
response to those concerns, not an additional list of experiments explicitly
mandated by the chair.

## Repository

- Preserved the runtime package and the existing inference configuration.
- Added a portable paper-ablation runner and machine-readable result snapshots.
- Added an independent final-label consistency checker.
- Made PowerShell data paths configurable while retaining legacy layouts.
- Added data-free tests and an offline GitHub Actions workflow.
- Separated publication source, aggregate results, documentation, and local data.
- Stopped tracking the runtime LLM cache; kept its local file.
- Retained the existing knowledge-base and submitted-prediction snapshots.

## Submission Checks Still Needed

The manuscript builds to eight A4 pages with its existing style files.
The current official camera-ready template, page limit, author emails,
and corresponding-author designation still need author confirmation.
No unprovided emails, correspondence marker, DOI, software license,
or acceptance-publication metadata have been invented.
