Data preparation
================

SpatialMap takes two ``.h5ad`` files as input.

**Reference** (``sc_file``): an annotated single-cell dataset.

- ``.X``: cell × gene expression matrix
- ``.obs['label']``: cell type annotations

**Target** (``srt_file``): the spatial transcriptomics dataset to be annotated.

- ``.X``: cell × gene expression matrix
- ``.obs['x']``, ``.obs['y']``: spatial coordinates of the cells

Each row of the target is a segmented cell. Cell segmentation is performed upstream of SpatialMap.

If the reference and target genes differ in content or order, SpatialMap uses the shared genes in the reference order.

Task-specific requirements:

- ``task='malignant'``: ``.obs['label']`` of the reference is ``True`` for malignant cells and ``False`` otherwise.
- ``task='cross_omics'``: the target does not need spatial coordinates. The target features (e.g. proteins) need to be matched to the corresponding genes of the reference.
