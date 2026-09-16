# Runtime Outputs

Fresh evaluation, prediction, and cache files belong here and are ignored
by Git. Use separate directories for each purpose, for example:

```text
outputs/ablation/                 Local out-of-fold experiment artifacts
outputs/local/                   Newly generated submission candidates
outputs/smoke/                   Offline smoke-test predictions
outputs/llm_cache.jsonl           Local API-response cache, not tracked
outputs/test_predictions.jsonl   Existing published submission snapshot
```

The last file is retained from the existing repository. Do not overwrite
it while trying a different model or generation setting; use a new output
path and review the results first.

Removing the cache from current Git tracking does not remove it from past
commits. No history rewriting is performed by this repository update.
