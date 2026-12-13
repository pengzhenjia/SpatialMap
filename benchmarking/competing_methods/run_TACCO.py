import numpy as np
import scanpy as sc
import tacco as tc

reference = sc.read_h5ad('ref.h5ad')
puck = sc.read_h5ad('tar.h5ad')

puck.X = puck.X.astype(np.float32)

tc.tl.annotate(puck, reference, 'label', result_key='prediction', multi_center=None, assume_valid_counts=True)
