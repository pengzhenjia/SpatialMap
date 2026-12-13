import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import cell2location
from cell2location.utils.filtering import filter_genes
from cell2location.models import RegressionModel

adata_ref = sc.read_h5ad('ref.h5ad')
adata_vis = sc.read_h5ad('tar.h5ad')

adata_ref.var['SYMBOL'] = adata_ref.var.index
adata_ref.var['GeneID-2'] = adata_ref.var.index
adata_ref.var.set_index('GeneID-2', drop=True, inplace=True)

adata_vis.var['SYMBOL'] = adata_vis.var_names
adata_vis.var['gene_ids'] = adata_vis.var_names
adata_vis.var.set_index('gene_ids', drop=True, inplace=True)

# reference signatures
selected = filter_genes(adata_ref, cell_count_cutoff=5, cell_percentage_cutoff2=0.03, nonz_mean_cutoff=1.12)
adata_ref = adata_ref[:, selected].copy()

RegressionModel.setup_anndata(adata=adata_ref, labels_key='label')
mod = RegressionModel(adata_ref)
mod.view_anndata_setup()

mod.train(max_epochs=250)
mod.plot_history(20)

adata_ref = mod.export_posterior(adata_ref, sample_kwargs={'num_samples': 1000, 'batch_size': 2500},
                                 export_slot='mod', add_to_varm=['means', 'stds', 'q05', 'q95'])

mod.save('./reference_signatures', overwrite=True)
adata_ref.write('./reference_signatures/sc.h5ad')

mod.plot_QC()

# estimated expression of each cell type
if 'means_per_cluster_mu_fg' in adata_ref.varm.keys():
    inf_aver = adata_ref.varm['means_per_cluster_mu_fg'][[f'means_per_cluster_mu_fg_{i}' for i in adata_ref.uns['mod']['factor_names']]].copy()
else:
    inf_aver = adata_ref.var[[f'means_per_cluster_mu_fg_{i}' for i in adata_ref.uns['mod']['factor_names']]].copy()
inf_aver.columns = adata_ref.uns['mod']['factor_names']


intersect = np.intersect1d(adata_vis.var_names, inf_aver.index)
adata_vis = adata_vis[:, intersect].copy()
inf_aver = inf_aver.loc[intersect, :].copy()

cell2location.models.Cell2location.setup_anndata(adata=adata_vis)
mod = cell2location.models.Cell2location(adata_vis, cell_state_df=inf_aver,
                                         N_cells_per_location=1,   # single-cell resolution target
                                         detection_alpha=20)
mod.view_anndata_setup()

mod.train(max_epochs=30000, batch_size=None, train_size=1)
mod.plot_history(1000)
plt.legend(labels=['full data training'])

adata_vis = mod.export_posterior(adata_vis, sample_kwargs={'num_samples': 1000, 'batch_size': mod.adata.n_obs})

mod.save('./cell2location_map', overwrite=True)
adata_vis.write('./cell2location_map/sp.h5ad')