import sys
import numpy as np
import scipy.sparse as sp
import scanpy as sc
import torch

sys.path.append('../spann')   # source code of the SPANN repository (preprocess.py, model.py)
from preprocess import *
from model import *

device = torch.device('cuda:0')

adata_rna = sc.read_h5ad('ref.h5ad')
adata_st = sc.read_h5ad('tar.h5ad')
adata_rna.X = sp.csr_matrix(adata_rna.X, dtype=np.float32)
adata_st.X = sp.csr_matrix(adata_st.X, dtype=np.float32)

adata_rna.obs['cell_type'] = adata_rna.obs['label']
adata_rna.obs['source'] = 'RNA'
adata_rna.obs = adata_rna.obs.drop('label', axis=1)

adata_st.obs['X'] = adata_st.obs['x']
adata_st.obs['Y'] = adata_st.obs['y']
adata_st.obs['source'] = 'Spatial'
adata_st.obs = adata_st.obs.drop(['x', 'y'], axis=1)

adata_cm, adata_spa, adata_rna = anndata_preprocess(adata_st, adata_rna, spatial_labels=False)
source_sp_ds, target_sp_ds, source_cm_dl, target_cm_dl, test_source_cm_dl, test_target_cm_dl = \
    generate_dataloaders(adata_cm, adata_spa, adata_rna)

enc, dec, x_dim, z_dim = generate_ae_params(adata_cm, adata_spa, adata_rna)
spann = SPANN_model(x_dim, z_dim, enc, dec, class_num=len(adata_rna.obs['cell_type'].unique()), device=device)

source_sp_ds, target_sp_ds, source_cm_dl, target_cm_dl, test_source_cm_dl, test_target_cm_dl = \
    generate_dataloaders(adata_cm, adata_spa, adata_rna, batch_size=256)
adata_source, adata_target, threshold_test = spann.train(
    source_cm_dl, target_cm_dl, source_sp_ds, target_sp_ds, adata_spa.obs[['X', 'Y']],
    test_source_cm_dl, test_target_cm_dl, np.array(adata_rna.obs['labels']), np.unique(adata_rna.obs['cell_type']),
    lr=2e-4, resolution=0.5, lambda_spa=0.001, lambda_cd=0.001, lambda_nb=10,
    maxiter=5000, miditer1=2000, miditer2=4000, miditer3=4000)

pre = np.array(adata_target.obs['pred_cls'].to_list())
