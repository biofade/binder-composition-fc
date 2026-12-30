# binder-composition-fc — Why AI-designed protein binders look so acidic (v1.1.0)

Portable analysis and figure-generation code for **Why AI-designed protein binders look so acidic: Data and Analysis Code** (`v1.1.0`).

**Authors:** Le Yu¹, Runji Bai², Wei Wei², Ting Wang²,†, Yan Lou²,†  
¹Shanghai Jiao Tong University School of Medicine, No. 1 Banxia Road, Pudong New Area, Shanghai 201318, China; ²Department of Orthopedic Surgery, Changzheng Hospital, Naval Military Medical University, No. 415, Fengyang Road, Huangpu District, Shanghai 200003, P.R.China.  
*Co-first authors: Le Yu (biofader@sjtu.edu.cn), Runji Bai (bairunji0311@163.com), Wei Wei (weiwei_90_usst@126.com). Co-corresponding authors: Ting Wang (wangt_boneleven@163.com), Yan Lou (louyanspine@gmail.com). ORCID iDs were not provided in the manuscript.*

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

Download the corrected archive from Zenodo ([10.5281/zenodo.25555706](https://doi.org/10.5281/zenodo.25555706)). The record delivers it as 27 byte-exact split parts: concatenate them in order as described in `README_RECONSTRUCT.md` in the record, verify the ZIP SHA-256, then unzip. Run the analysis scripts from `02_data/code/`, then run `figure_scripts/plot_figure1.py`–`plot_figure4.py` (see each script's `--help`).

## Licenses & Citation

- **Code:** MIT License
- **Curated data, natural-control references, documentation, and figures (Zenodo):** CC BY 4.0
- **Suggested citation:** Le Yu, Runji Bai, Wei Wei, Ting Wang, and Yan Lou (2026). *Why AI-designed protein binders look so acidic: Data and Analysis Code* (`v1.1.0`) [Data set]. Zenodo. [10.5281/zenodo.25555706](https://doi.org/10.5281/zenodo.25555706)
- Please cite the associated article and the Zenodo archive ([10.5281/zenodo.25555706](https://doi.org/10.5281/zenodo.25555706)).
