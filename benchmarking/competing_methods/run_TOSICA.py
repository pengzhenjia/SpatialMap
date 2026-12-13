import warnings
import scanpy as sc
import TOSICA
warnings.filterwarnings('ignore')

ref_adata = sc.read_h5ad('ref.h5ad')
query_adata = sc.read_h5ad('tar.h5ad')

ref_adata.obs['Celltype'] = ref_adata.obs['label']
ref_adata.obs = ref_adata.obs.drop('label', axis=1)

project = 'TOSICA_output'
# gene set mask: 'human_gobp' for human data, 'mouse_gobp' for mouse data
TOSICA.train(ref_adata, gmt_path='human_gobp', label_name='Celltype', project=project)

# TOSICA saves the weights of every epoch as model-{epoch}.pth without model selection;
# the weights after the first epoch (model-0.pth) are used, as in the official TOSICA tutorial
new_adata = TOSICA.pre(query_adata, model_weight_path=f'./{project}/model-0.pth', project=project)