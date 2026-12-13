library(Seurat)
library(reticulate)
# .h5ad files are read with the python package anndata through reticulate;
# "reticulate" is the name of a conda environment with anndata installed, replace it with your own
use_condaenv("reticulate", required = TRUE)
anndata <- import("anndata")

reference_adata <- anndata$read_h5ad("ref.h5ad")
query_adata <- anndata$read_h5ad("tar.h5ad")

# reference: Seurat object with cell type labels from .obs['label']
reference_expression <- t(reference_adata$X)
reference_meta <- as.data.frame(reference_adata$obs)
reference_genes <- reference_adata$var_names
cell_labels <- reference_adata$obs$label
reference <- CreateSeuratObject(counts = reference_expression, meta.data = reference_meta)
reference$cell_type <- cell_labels
rownames(reference) <- reference_genes

# query (target)
query_expression <- t(query_adata$X)
query_meta <- as.data.frame(query_adata$obs)
query_genes <- query_adata$var_names
query <- CreateSeuratObject(counts = query_expression, meta.data = query_meta)
rownames(query) <- query_genes

gene_names <- reference_adata$var_names$to_list()
rownames(reference[["RNA"]]) <- make.unique(gene_names)
reference <- SCTransform(reference, verbose = FALSE)

gene_names <- query_adata$var_names$to_list()
rownames(query[["RNA"]]) <- make.unique(gene_names)
# remove the spatial coordinates from the metadata
query@meta.data$x <- NULL
query@meta.data$y <- NULL
query <- SCTransform(query, verbose = FALSE)

# label transfer from the reference to the query
anchors <- FindTransferAnchors(reference = reference, query = query, normalization.method = "SCT", dims = 1:30)
predictions <- TransferData(anchorset = anchors, refdata = reference$cell_type, dims = 1:30)
query <- AddMetaData(query, metadata = predictions)

pre <- query$predicted.id
