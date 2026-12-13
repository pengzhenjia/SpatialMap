# Benchmarking

This folder contains the code used to run SpatialMap and the competing methods on the benchmarking datasets and to evaluate their predictions.

- `competing_methods/`: scripts used to run the competing methods.
- `evaluate_benchmarking.ipynb`: computes the evaluation metrics of all methods from the cell-level predictions.

The processed datasets (one zip file per dataset) and the cell-level predictions of all methods (`<dataset>_benchmarking.csv.gz`, in `benchmarking_results.zip`) are available at [Zenodo](https://doi.org/10.5281/zenodo.25062436).

## SpatialMap

SpatialMap was run on each target sample of the benchmarking datasets as follows (parameters not given are taken from the defaults in [config.py](../SpatialMap/config.py)):

```python
from SpatialMap import SpatialMap
```

#### Human NSCLC

```python
model = SpatialMap.SpatialMap(sc_file, srt_file)
pre = model.run()
```

#### Mouse hippocampal formation

```python
model = SpatialMap.SpatialMap(sc_file, srt_file)
pre = model.run()
```

#### Mouse MOP

```python
model = SpatialMap.SpatialMap(sc_file, srt_file)
pre = model.run()
```

#### Mouse hypothalamic preoptic region

Ependymal cells are a rare cell type in this dataset, so their weight in the classification loss of the pre-training stage was increased with `weight_dict`:

```python
model = SpatialMap.SpatialMap(sc_file, srt_file, weight_dict={'ependymal cells': 15})
pre = model.run()
```

#### Human pancreatic cancer, Xenium

```python
model = SpatialMap.SpatialMap(sc_file, srt_file)
pre = model.run()
```

#### Human OV, HCC and COAD

```python
model = SpatialMap.SpatialMap(sc_file, srt_file)
pre = model.run()
```

#### Simulation

```python
model = SpatialMap.SpatialMap(sc_file, srt_file)
pre = model.run()
```

## Competing methods

Each script in `competing_methods/` runs one method on one sample, following the official tutorial of the method.
