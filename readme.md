# SpatialMap: spatially-aware cell typing for subcellular spatial transcriptomics

Here, we present SpatialMap, a spatially-aware deep cell typing framework that integrates graph neural networks (GNNs) with transfer learning to assign cellular identities in subcellular spatial transcriptomics (ST) data. Across simulated and real-world subcellular ST datasets, SpatialMap consistently outperformed state-of-the-art methods and showed strong robustness and scalability across diverse tissue types and platforms, including CosMx, MERFISH, Xenium and seqFISH.

![Overview](Figure/overview.jpg)

## Installation

SpatialMap is implemented based on PyTorch and PyTorch Geometric. We recommend installing it in a separate conda environment:

```bash
# 1. Create and activate an environment
conda create -n spatialmap python=3.8
conda activate spatialmap

# 2. Install PyTorch and PyTorch Geometric (e.g. for CUDA 10.2)
pip install torch==1.9.1+cu102 -f https://download.pytorch.org/whl/torch_stable.html
pip install torch-scatter==2.0.9 torch-sparse==0.6.12 -f https://data.pyg.org/whl/torch-1.9.1+cu102.html
pip install torch-geometric==2.0.3

# 3. Install SpatialMap
git clone https://github.com/pengzhenjia/SpatialMap.git
cd SpatialMap
pip install -e .
```

For other CUDA versions and the tested versions of the dependencies, see [Installation](https://spatialmap.readthedocs.io/en/latest/installation.html).

## Input data

SpatialMap takes two `.h5ad` files as input:

- **Reference** (`sc_file`): an annotated single-cell dataset, with the cell × gene expression matrix in `.X` and the cell types in `.obs['label']`.
- **Target** (`srt_file`): the spatial transcriptomics dataset to be annotated, with the cell × gene expression matrix in `.X` (one row per segmented cell) and the spatial coordinates in `.obs['x']` and `.obs['y']`.

Genes are matched by name (`.var_names`). If the reference and target genes differ in content or order, SpatialMap uses the shared genes in the reference order. See [Data preparation](https://spatialmap.readthedocs.io/en/latest/data_preparation.html) for details.

## Quick start

```python
from SpatialMap import SpatialMap

model = SpatialMap.SpatialMap(sc_file, srt_file, device='cuda:0')

# predicted cell type of each target cell, in the order of the target cells
pre = model.run()
```

Parameters not given are taken from the defaults in [config.py](./SpatialMap/config.py).

## Tutorials

For the step-by-step usage and the other tasks (novel cell type discovery, malignant cell identification and cross-omics cell typing), see the [tutorials](https://spatialmap.readthedocs.io).

## Citation

Jia et al.  SpatialMap: A Scalable Deep Learning Method for Cell Typing in Subcellular Spatial Transcriptomics

bioRxiv, 2025.  [Preprint link](https://doi.org/10.1101/2025.07.03.662904)
