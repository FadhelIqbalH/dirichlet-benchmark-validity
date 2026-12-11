# Do Dirichlet Benchmarks Choose the Right Adaptation Strategy for a Target Institution in Federated Medical Image Classification?

Research code accompanying the manuscript by **Danish Rafie Ekaputra, Fadhel Iqbal Hidayatullah, Regina Avril Putri P., and Keira Myeisharinna Putri P.** (Department of Statistics, Institut Teknologi Sepuluh Nopember, Indonesia).

## Overview

This study examines whether adaptation strategies selected on synthetic Dirichlet client partitions transfer to unseen real institutions in federated medical image classification. A frozen DINOv2 ViT-S/14 encoder supplies image representations, while FedAvg trains a linear classification head. Five post-hoc strategies are compared: Global, Fine-tune, Global + kNN, Local NCM, and Local Head. Evaluation uses leave-one-institution-out folds, balanced accuracy, selection regret, selection error, strategy agreement, Kendall rank correlation, and local-over-global crossover budgets.

## Repository structure

```text
.
├── notebooks/
│   ├── fed_isic2019.ipynb
│   ├── gdrbench.ipynb
│   └── camelyon17_wilds.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── CITATION.cff
```

## Datasets and experiment settings

| Dataset | Modality | Target folds | Train / test images (manuscript) | Dirichlet alpha values |
| --- | --- | ---: | ---: | --- |
| [Fed-ISIC2019](https://huggingface.co/datasets/flwrlabs/fed-isic2019) | Dermoscopy | 4 institutions, 6 acquisition clients | 18,597 / 4,650 | 0.1, 0.5, 1, 100 |
| GDRBench | Fundus imaging | 7 domains | 19,104 / 4,774 | 0.1, 0.5, 1, 10 |
| [Camelyon17-WILDS](https://huggingface.co/datasets/pangwei/wilds-camelyon17) | Histopathology | 5 hospitals | 394,796 / 61,158 | 0.1, 0.5, 1, 10 |

The notebooks retain the original data-loading implementations, including the GDRBench Google Drive download configured in its notebook and the revision-specific Camelyon17 archive. Model weights are downloaded from [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small). Raw datasets, pretrained weights and extracted feature files are not distributed here. Obtain the datasets from their respective sources and comply with their access conditions and terms.

## Installation

Python 3.11 is recommended (3.11.18 was recorded in the original Fed-ISIC2019 notebook). Use a fresh virtual environment and a CUDA-capable GPU for feature extraction and the replication experiments. A T4 was used in the manuscript experiments. The dependency list records direct packages, not an exact frozen training environment; original versions for all packages are unavailable. PyTorch 2.9.1 (CPU) was recorded in the original Fed-ISIC2019 analysis environment, not necessarily the GPU training environment.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter lab
```

For GPU execution, install a PyTorch distribution compatible with your CUDA driver if needed. Internet access and substantial free disk space are required for dataset and model downloads.

## Reproduce the experiments

1. Open one notebook from `notebooks/` in JupyterLab, or import it into Kaggle with Internet enabled and a GPU accelerator.
2. Run all cells in sequence, starting with a fresh working directory for each experiment.
3. The notebook downloads the raw data, constructs the original split, extracts frozen DINOv2 features, and stores a local intermediate `.npz` cache. No precomputed feature file is required.
4. The notebook trains the federated heads, evaluates adaptation strategies and writes analysis outputs. The scientific configuration is defined inside each notebook.

Fed-ISIC2019 uses GPU feature extraction when available and CPU federated-head experiments. Its outputs include `results/`, `logs/`, `decisions.csv`, and `summary.md`. The two replication notebooks use GPU-enabled experiment code and write to `results_gdrbench_full/` and `results_camelyon17_full/`. Keep generated caches and outputs local. For a genuinely fresh experiment, remove only the relevant previously generated caches/results or use a new working directory; Fed-ISIC2019 resumes completed result chunks by design.

### Data checks and reproducibility status

- Fed-ISIC2019 checks the original FLamby train/test counts and acquisition center IDs. Fold execution is sequential rather than multiprocessing after feature extraction, to avoid CUDA/fork issues.
- GDRBench checks seven domains (APTOS, DDR, DeepDR, FGADR, IDRiD, Messidor, RLDR) and the manuscript split totals. The original notebook described a different domain inventory; the exact raw archive used for the manuscript has not yet been verified. If the audit fails, obtain the matching dataset release rather than changing the split or filtering examples just to pass the check.
- Camelyon17-WILDS checks the manuscript split totals and exact per-hospital overall 50:50 class balance. The original slide-split code is retained. If the audit fails, verify the original source and split.
- These are static-validated research notebooks, not an independently reproduced release. The data downloads, full GPU execution, and agreement with the published numerical results have not been verified for this package. Matching counts alone do not prove identical sample membership.

The supplied code preserves the original training hyperparameters, seeds, adaptation algorithms, and data-split implementations. Changes are limited to execution setup, documentation, cache handling, data checks, and sequential CPU fold scheduling. The Fed-ISIC2019 notebook also retains the original optional, unreported control-client experiment; it is not a primary selection benchmark in the manuscript.

## Main findings reported in the manuscript

At Dirichlet alpha = 1, the manuscript reports more than one balanced-accuracy point of mean selection regret at all nonzero tested budgets in the three datasets. Across absolute label budgets, reported mean regret ranges are 1.54–7.95 points (Fed-ISIC2019), 1.43–2.41 (GDRBench), and 4.56–6.57 (Camelyon17-WILDS). These are manuscript-reported results, not newly reproduced outputs.

## Citation

See `CITATION.cff` for authorship and manuscript title. Publication venue, DOI and a permanent release link can be added once available.

## License and data use

A software license has not yet been selected. No permission to reuse or redistribute the code is granted by this README; confirm the license with the authors before public release. Dataset and model terms apply independently.
