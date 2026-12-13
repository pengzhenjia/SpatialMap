Installation
============

SpatialMap is implemented based on PyTorch and PyTorch Geometric. It can run on either GPU or CPU, and GPU is recommended for improved efficiency. To use GPU, please make sure that the GPU driver and a CUDA-compatible version of PyTorch are correctly installed.

We recommend installing SpatialMap in a separate `conda <https://www.anaconda.com/download>`_ environment:

.. code-block:: bash

   # 1. Create and activate an environment called spatialmap
   conda create -n spatialmap python=3.8
   conda activate spatialmap

   # 2. Install PyTorch and PyTorch Geometric (e.g. for CUDA 10.2)
   pip install torch==1.9.1+cu102 -f https://download.pytorch.org/whl/torch_stable.html
   pip install torch-scatter==2.0.9 torch-sparse==0.6.12 -f https://data.pyg.org/whl/torch-1.9.1+cu102.html
   pip install torch-geometric==2.0.3

   # 3. Install SpatialMap
   git clone https://github.com/pengzhenjia/SpatialMap.git
   cd SpatialMap
   pip install -e .

   # 4. (Optional) Add the environment to Jupyter to run the tutorials
   pip install ipykernel
   python -m ipykernel install --user --name=spatialmap

The commands in step 2 install the versions used in our environment. For other CUDA versions (e.g. for recent GPUs that do not support CUDA 10.2), please install the matching versions of `PyTorch <https://pytorch.org/get-started/previous-versions/>`_ and `PyTorch Geometric <https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html>`_, including torch-sparse, which is required for graph partitioning.

SpatialMap was developed and tested with python 3.8, torch 1.9.1 (CUDA 10.2), torch-scatter 2.0.9, torch-sparse 0.6.12, torch-geometric 2.0.3, scanpy 1.9.8, numpy 1.24.3, pandas 2.0.3 and scikit-learn 1.3.2.