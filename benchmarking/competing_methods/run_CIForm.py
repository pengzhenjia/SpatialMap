import os
import pandas as pd
import scanpy as sc
import CIForm as CI

adata_sc = sc.read_h5ad('ref.h5ad')
adata_sp = sc.read_h5ad('tar.h5ad')

name = 'CIForm_output'
os.makedirs(f'./{name}/sc', exist_ok=True)
os.makedirs(f'./{name}/sp', exist_ok=True)
pd.DataFrame(adata_sc.obs['label'].to_list()).to_csv(f'./{name}/sc/Labels.csv', index=False)
pd.DataFrame(adata_sp.obs['label'].to_list()).to_csv(f'./{name}/sp/Labels.csv', index=False)
pd.DataFrame(adata_sc.X).to_csv(f'./{name}/sc/sc.csv')
pd.DataFrame(adata_sp.X).to_csv(f'./{name}/sp/sp.csv')

# s: length of a sub-vector, set to the number of genes
s = adata_sc.shape[1]

# heads is fixed to 64 inside ciForm() of the official CIForm.py, and d_model (= s) must be divisible by heads;
# before running, set heads to the divisor of s closest to 64
CI.ciForm(s, [f'./{name}/sc/'], ['sc'], f'./{name}/sp/', 'sp')