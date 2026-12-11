# MOFI: Multi-Omics Fate Inference

MOFI reconstructs continuous cell-state dynamics from time-series single-cell multi-omics data. It combines cross-modality mapping with models of cell-state change and population growth to study developmental trajectories, cell fates and molecular perturbations.

![MOFI framework](web/assets/Figure1.png)

## System requirements and installation

Use Python 3.10, PyTorch 2.6.0 with CUDA 12.4, and an NVIDIA GPU.

Clone the repository and create a clean Python 3.10 environment. Run the following commands from the repository root after activating that environment.

```bash
git clone https://github.com/jiantaoShen12/MOFI.git
cd MOFI
conda create -n mofi python=3.10 pip -y
conda activate mofi
python -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

Install the pinned dependencies on Windows.

```bash
python -m pip install -r requirements.txt -c requirements-windows-lock.txt
```

On Linux, use the platform-independent requirements.

```bash
python -m pip install -r requirements.txt
```

Install MOFI in the active environment and verify the CUDA build and input files.

```bash
python -m pip install -e . --no-deps
python -m pip check
python -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.version.cuda); print(torch.ones(1, device='cuda'))"
python scripts/check_paper_data.py
```

Install a compatible NVIDIA driver before running with CUDA. The Windows Sankey figure export uses Microsoft Edge in headless mode; Linux uses Kaleido. The fitted UMAP models require the versions specified in `requirements.txt`. See [data notes](paper_data/README.md) for the processed inputs, source datasets and fitted models used by the biological notebooks.

## Examples

The notebooks below fit the simulation model and analyze four biological datasets. See the [data notes](paper_data/README.md) for inputs and figure settings.

Run one notebook at a time so the kernel can release the model and arrays before the next run. The command-line runner uses the active Python environment and saves the executed notebook in `results/executed/`.

```bash
python scripts/execute_notebook.py notebooks/00_simulation_training_and_figure2.ipynb
```

In JupyterLab, launch `python -m jupyterlab` from the repository root and select the Python kernel for this environment. Analysis outputs are saved in `results/`.

| Notebook | Analysis |
| --- | --- |
| [Simulation](notebooks/00_simulation_training_and_figure2.ipynb) | Full-data fit, trajectories, potential landscape and growth rates |
| [Kidney organoids](notebooks/01_gse213152_and_figure3.ipynb) | RNA–ATAC dynamics, cell fates and marker expression |
| [HSPCs](notebooks/02_hspc_31800_and_figure4.ipynb) | RNA–protein dynamics and MkP perturbation |
| [Human organoids](notebooks/03_human_organoid_and_figure5.ipynb) | Developmental programs and PRTG dynamics |
| [Cortical development](notebooks/04_cortical_development_and_figure6.ipynb) | Lineage transitions and ERBB4 perturbation |

The site serves the manuscript figure layouts. The notebooks produce the computational panels from the released data, fitted models, or archived source tables. Fig. 1 is an overview schematic. The Fig. 2G comparator trajectories and Fig. 4D enrichment network are present in the manuscript layouts and lack an executable replay in this release. See the [figure inputs](paper_data/README.md) for the inputs and the replay steps for each archived result.

## Simulation holdout benchmark

Recompute the Figure 2F and Supplementary Table 1 distances and regenerate the holdout plot.

```bash
python scripts/simulation/replay_figure2_benchmark.py
```

The [benchmark guide](datasets/simulation/benchmark/README.md) describes the predictions, reference scores and MOFI refitting commands.

## Simulation runtime

The recorded CUDA simulation training run took about **152 seconds**.

## Code

Paths below are relative to the repository root.

| Directory | Contents |
| --- | --- |
| `src/` | MOFI implementation in `CytoBridge/`, with the `mofi/` import alias. `Map/` handles cross-modality mapping, `tl/` simulation fitting and dynamics, `pp/` preprocessing, and `pl/` plotting and perturbation analysis. |
| `configs/` | Simulation training, analysis and perturbation settings, with selected cell indices and gene lists in `analysis_inputs/`. |
| `notebooks/` | Simulation training and analyses for Figures 2–6; `mofi_notebook.py` provides shared notebook helpers. |
| `scripts/` | Notebook execution and simulation data generation, training, evaluation and plotting. |
| `datasets/simulation/` | Simulation inputs and reference gene-expression values. |
| `models/simulation/` | Fitted simulation models and evaluation results. |
| `downstream/plotting/` | Additional plotting routines for the biological analyses. |
| `paper_data/` | Processed biological inputs, fitted models, projections and source notes for the notebooks. |
| `web/` | Interactive website, paper figures in `assets/`, and sampled trajectories in `demo_data/`. |

## Interactive examples

The [web demo](https://jiantaoshen12.github.io/MOFI/) shows simulated and kidney organoid trajectories. To view it locally, run this command from the repository root:

```bash
python -m http.server 8000 --directory web
```

Open <http://localhost:8000/> in your browser.

## Citation

The paper citation will be added after publication.

## License

[MIT](LICENSE).
