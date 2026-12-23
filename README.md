# binder-composition-fc

Portable analysis and figure-generation code for **Sequence composition of designed protein binder candidates and its association with Fc-fusion expression and size-exclusion profiles** (`v1.1.0`).

The complete audited data archive (composition sets, sequence metrics, SCOPe 2.08 natural-control references, figure source data, and 600-DPI/vector figures) is hosted on Zenodo at [10.5281/zenodo.25555706](https://doi.org/10.5281/zenodo.25555706).

## Contents

- `code/` — sequence-metric calculation, natural-control construction, composition sensitivity, target-cluster bootstrap inference, table reproduction, and shared utilities.
- `figure_scripts/` — scripts generating Figures 1–4.
- `requirements.txt` — pinned Python dependencies (Python >= 3.12).
- `CITATION.cff` — citation metadata.
- `LICENSE` — MIT license for code.

## Quick Start

```bash
python -m pip install -r requirements.txt
```

Download and unpack `binder-composition-fc-v1.1.0.zip` from Zenodo ([10.5281/zenodo.25555706](https://doi.org/10.5281/zenodo.25555706)), run the analysis scripts from `02_原始数据/code/`, then run `plot_figure1.py`–`plot_figure4.py` (see each script's `--help`).

## Licenses & Citation

- **Code:** MIT License
- **Curated data, natural-control references, documentation, and figures (Zenodo):** CC BY 4.0
- Please cite the associated article and the Zenodo archive ([10.5281/zenodo.25555706](https://doi.org/10.5281/zenodo.25555706)).
