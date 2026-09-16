# Local Data

Place the official task files here:

```text
data/train.json   1,600 labeled records used for local validation
data/val.json       400 released validation inputs
data/test.json    1,000 released test inputs
```

These filenames are ignored by Git. Obtain the dataset through the task
organizers' distribution channel and follow the terms supplied with it.
Do not fabricate validation/test gold labels.

The experiment runner accepts `--train /path/to/train.json`.
PowerShell wrappers also accept explicit paths or `HARA_DATA_DIR`; otherwise
they check this directory and then the legacy parent-directory data layout.
An explicitly selected path is never silently replaced with another dataset.

Unit tests construct synthetic records in memory. They do not download data.
Official-data integration tests are skipped when train/validation files are
not available.
