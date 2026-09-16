# Camera-Ready Manuscript

The verified eight-page camera-ready PDF, TeX source, figures, bibliography,
and CCL style files are kept in the local workspace but are intentionally
excluded from this repository push.

When the local paper directory is available, build it with a TeX distribution
containing pdfLaTeX, BibTeX, and latexmk:

```text
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The local source and PDF are the same artifacts prepared for the camera-ready
revision, not a regenerated report with different model results. The final
paper files are not part of this push by request.
The current official template and page limit have not been independently
verified. The existing `ccl2025-en.sty` is preserved; author emails and a
corresponding-author marker were not supplied.

See [the change summary](../docs/camera-ready.md) and
[the evaluation protocol](../docs/reproducibility.md).
