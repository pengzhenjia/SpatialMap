import scanpy as sc
from spSeudoMap.pred_cellf_spSeudoMap import pred_cellf_spSeudoMap

adata_sc = sc.read_h5ad('ref.h5ad')
adata_sp = sc.read_h5ad('tar.h5ad')

adata_sp = pred_cellf_spSeudoMap(adata_sp=adata_sp, adata_sc=adata_sc, count_from_raw=False,
                                 gpu=True, celltype='label', num_markers=40,
                                 mixture_mode='default', seed_num=0,
                                 mk_ratio_fix=False, mk_ratio=2, pseudo_num_genes=40,
                                 pseudo_frac_m=0.5, pseudo_frac_std=0.1, num_top_genes=20,
                                 nmix=10, npseudo=20000, alpha=0.6, alpha_lr=5, emb_dim=64,
                                 batch_size=512, n_iterations=3000, init_train_epoch=10,
                                 outdir='./spSeudoMap_output', return_format='anndata')
