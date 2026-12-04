# Predicting Single-Cell Perturbation Responses Across Contexts with Graph-Guided Residual Transfer

<p align="center">
  <a href="https://medium.com/stanford-cs224w/predicting-single-cell-perturbation-responses-across-contexts-with-graph-guided-residual-transfer-f5859fcf6f99"><img src="https://img.shields.io/badge/Medium-Blog-12100E?style=flat&amp;logo=medium&amp;logoColor=white" alt="Read the article on Medium"></a>
  &nbsp;
  <a href="https://web.stanford.edu/class/cs224w/"><img src="https://img.shields.io/badge/Stanford-CS224W-8C1515?style=flat" alt="Stanford CS224W"></a>
  &nbsp;
  <a href="notebooks/experiments"><img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626?style=flat&amp;logo=jupyter&amp;logoColor=white" alt="Jupyter notebooks"></a>
</p>

We introduce **GRAFT-scPBM** (Graph-guided Residual Aggregation for Few-shot Transfer), a method for
**few-shot cross-context perturbation prediction**. We show that biological networks can help predict
perturbation responses in a new cellular context from a limited number of paired measurements.

With just **128 paired perturbations**, GRAFT predicts how thousands of other knockdowns affect
gene expression in the destination context. It outperformed the strongest of the
[four adapted perturbation baselines](notebooks/experiments/02_baseline_comparison.ipynb) in
**all seven Orion and TeloHAEC comparisons**. On Orion’s essential genes, GRAFT achieved lower
prediction error than every tested baseline in both transfer directions, including the same model
without the biological network.

<p align="center">
  <img src="assets/knockdown_overview.png" width="100%" alt="A gene knockdown changes expression across five genes. GRAFT uses the measured response in cell line A and weighted residuals from paired knockdowns to predict the response in cell line B." />
</p>

---

## Install

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Choose the environment you need from
[`pyproject.toml`](pyproject.toml).

```bash
uv sync --locked                                   # Core library
uv sync --locked --extra analysis                  # Notebooks and figures
uv sync --locked --extra analysis --extra prepare  # Also prepare broader Orion measurements
```

For JupyterLab, install the `analysis` extra and activate the environment with
`source .venv/bin/activate` (macOS or Linux) or `.\.venv\Scripts\Activate.ps1` (Windows PowerShell).

---

## Repository layout

```text
GRAFT-scPBM/
├── data/        Dataset sources, checksums and split assignments
├── src/graft/   Data loaders, graphs, models, fitting and evaluation
├── config/      Shared comparison settings
├── notebooks/   Worked example, data analysis and experiments
├── results/     Published results in JSON
└── tests/       Unit tests organised by package
```

---

## Running Experiments

Each experiment is a self-contained notebook in [`notebooks/experiments/`](notebooks/experiments)
with shared settings in [`config/transfer.yaml`](config/transfer.yaml). From the repository root,
choose one of the commands below to open a notebook in JupyterLab.

```bash
# 0. Walkthrough — graph-guided residual message passing in PyG
jupyter lab notebooks/walkthroughs/graph_guided_residual_transfer.ipynb

# 1. Essential genes — cross-context prediction in both directions
jupyter lab notebooks/experiments/01_orion_essential_genes.ipynb

# 2. Baselines — Zo-1, KiPERT, RELAY, PerturbMap and Correct and Smooth
jupyter lab notebooks/experiments/02_baseline_comparison.ipynb

# 3. Graph ablations — omission, degree-preserving rewiring and label permutation
jupyter lab notebooks/experiments/03_graph_ablations.ipynb

# 4. Biological representations — STRING beyond GenePT, GO and Reactome
jupyter lab notebooks/experiments/04_biological_representations.ipynb

# 5. Generalisation — anchor selection and graph coverage across contexts
jupyter lab notebooks/experiments/05_cross_context_generalisation.ipynb

# 6. Context-specific changes — predicting expression shifts between cell lines
jupyter lab notebooks/experiments/06_context_specific_changes.ipynb

# 7. Independent evaluation — H1 to KOLF2.1J stem-cell transfer
jupyter lab notebooks/experiments/07_independent_stem_cell_transfer.ipynb
```

**Getting started.** The [walkthrough](notebooks/walkthroughs/graph_guided_residual_transfer.ipynb)
needs no external data. For an introduction to the paired measurements, see the
[Orion data analysis](notebooks/data_analysis/orion_paired_responses.ipynb).

**Datasets.** We evaluate on X-Atlas/Orion, TeloHAEC and two independent stem-cell studies.
The repository includes [split assignments](data/splits) and a [dataset registry](data/sources.json)
with source URLs and checksums. Request the processed panels from the authors and place them
under `data/prepared/`.

**Results.** [Published results](results/published) include prediction metrics, graph ablations
and per-target comparisons. For broader Orion, notebooks 05 and 06 default to the per-target
scores in the processed panels. To refit, install the `prepare` extra, place the listed Parquet
files under `data/raw/orion/` and set `broader_input = "refit"` in the notebook.

---

## Citation

```bibtex
@misc{lu2026graft,
  title  = {Predicting Single-Cell Perturbation Responses Across Contexts with Graph-Guided Residual Transfer},
  author = {Lu, Joyce and Aphale, Siddharth and Saxena, Jhankar},
  year   = {2026},
  note   = {Stanford CS224W course project},
  url    = {https://github.com/siddharthaphale/GRAFT-scPBM}
}
```

---

## License & attribution

The code is available under the [MIT License](LICENSE). Please cite the original studies for
[X-Atlas/Orion](https://doi.org/10.1101/2025.06.11.659105), [TeloHAEC](https://doi.org/10.1039/D6DD00287K),
[H1](https://doi.org/10.64898/2026.05.16.725005) and [KOLF2.1J](https://doi.org/10.1038/s41587-026-03199-w)
when using their data.
