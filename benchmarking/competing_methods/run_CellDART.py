import scanpy as sc
from CellDART.pred_cellf_celldart import pred_cellf_celldart

adata_sc = sc.read_h5ad('ref.h5ad')
adata_sp = sc.read_h5ad('tar.h5ad')

adata_sp = pred_cellf_celldart(adata_sp=adata_sp, adata_sc=adata_sc, count_from_raw=False,
                               gpu=True, celltype='label', num_markers=20,
                               nmix=8, npseudo=20000, alpha=0.6, alpha_lr=5, batch_size=512,
                               emb_dim=64, n_iterations=3000, init_train_epoch=10,
                               outdir='./CellDART_output', return_anndata=True)

