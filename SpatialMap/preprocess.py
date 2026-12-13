import numpy as np
import scanpy as sc
from sklearn.neighbors import NearestNeighbors

def get_KNN_edge_index(pos,Kn=3):

    nbrs = NearestNeighbors(n_neighbors=Kn+1, algorithm='auto').fit(pos)
    distances, indices = nbrs.kneighbors(pos)
    edge_list = np.array([[i, indices[i, j]] for i in range(len(pos)) for j in range(1, Kn+1)])

    return edge_list


def cell_standardize(x):
    epsilon = 1e-8
    means = np.mean(x, axis=1, keepdims=True)
    stds = np.std(x, axis=1, keepdims=True)
    stds[stds == 0] = epsilon
    return (x - means) / stds


def gene_standardize(x, max_value=10):
    epsilon = 1e-8
    means = np.mean(x, axis=0, keepdims=True)
    stds = np.std(x, axis=0, keepdims=True)
    stds[stds == 0] = epsilon
    return np.clip((x - means) / stds, -max_value, max_value)


def normalize(sc_x, srt_x, binary=False):

    if not binary:
        return cell_standardize(sc_x), cell_standardize(srt_x)

    target_sum = float(np.median(sc_x.sum(axis=1)))

    def lognorm(x):
        totals = x.sum(axis=1, keepdims=True)
        x = np.divide(x, totals, out=np.zeros_like(x, dtype=float), where=totals > 0) * target_sum
        return np.log1p(x)

    return cell_standardize(gene_standardize(lognorm(sc_x))), cell_standardize(gene_standardize(lognorm(srt_x)))


def align_genes(sc_adata, srt_adata):

    sc_genes = list(sc_adata.var_names)
    srt_genes = list(srt_adata.var_names)

    if sc_genes == srt_genes:
        return sc_adata, srt_adata, None

    srt_gene_set = set(srt_genes)
    common_genes = [g for g in sc_genes if g in srt_gene_set]
    if len(common_genes) == 0:
        raise ValueError('The reference and target data share no genes.')
    print(f'Aligning genes: using {len(common_genes)} shared genes in the reference order (reference: {len(sc_genes)}, target: {len(srt_genes)}).')

    common_gene_set = set(common_genes)
    if len(common_genes) < len(sc_genes):
        sc_adata = sc_adata[:, common_genes]
    if len(common_genes) < len(srt_genes):
        srt_adata = srt_adata[:, [g for g in srt_genes if g in common_gene_set]]

    srt_position = {g: i for i, g in enumerate(srt_adata.var_names)}
    gene_order = [srt_position[g] for g in common_genes]
    if gene_order == list(range(len(gene_order))):
        gene_order = None

    return sc_adata, srt_adata, gene_order


def load_data(scfilename,srtfilename,Kn=3,spatial=True,binary=False):

    sc_adata=sc.read_h5ad(scfilename)
    srt_adata=sc.read_h5ad(srtfilename)
    
    sc_adata, srt_adata, gene_order = align_genes(sc_adata, srt_adata)

    cell_types=sorted(list(set(sc_adata.obs['label'])))

    sc_x=sc_adata.X
    sc_y= list(sc_adata.obs['label'])
    srt_x= srt_adata.X
    
    if hasattr(sc_x, 'toarray'):
        sc_x = sc_x.toarray()
    if hasattr(srt_x, 'toarray'):
        srt_x = srt_x.toarray()

    cell_type_dict = {}
    inverse_dict = {}    
    for i, cell_type in enumerate(cell_types):
        cell_type_dict[cell_type] = i
        inverse_dict[i] = cell_type
    sc_y = np.array([cell_type_dict[x] for x in sc_y])
    
    srt_edges = None
    if spatial:
        srt_p=srt_adata.obs[['x','y']]
        srt_edges = get_KNN_edge_index(srt_p, Kn)
        undirected_edges = []
        for edge in srt_edges:
            u, v = edge
            undirected_edges.append([u, v])
            undirected_edges.append([v, u])
        srt_edges=undirected_edges
    

    #preprocess
    #replace nan
    srt_x = np.nan_to_num(srt_x, nan=0)
    sc_x = np.nan_to_num(sc_x, nan=0)
    #normalize
    sc_x, srt_x = normalize(sc_x, srt_x, binary)
    
    if gene_order is not None:
        srt_x = srt_x[:, gene_order]
  
    return sc_x, sc_y, srt_x, srt_edges, cell_type_dict, inverse_dict
