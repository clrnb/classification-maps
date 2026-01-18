# Requirements

## Conda 
Create and start the conda environment:

```sh
    conda env create -f environment.yml 
    conda activate xai-venv
```

Export env:
```sh
    conda env export | grep -v "^prefix: " > environment.yml
```

Update env:
```sh
conda env update --file local.yml --prune
```

## `peepholelib` library 
```sh
git clone [https://github.com/SSIGPRO/peepholelib.git](https://github.com/SSIGPRO/peepholelib.git)
```

# Repository Layout
The repository is divided into experiments for each NN: Mobilenet v2 (`mobilenet`), Vgg16 (`vgg`) and ViTb16 (`ViT`).
In each network folder, there's the following files:
- Parsing dataset file (`[nn]_dataset.py`): Responsible for parsing Cifar100 dataset
- Peephole file (`[nn]_ph.py`): Responsible for performing SVD on the activations of the NN and creating the `corevectors` and `peepholes` necessary for the creation of classification-maps.
- Experiment file (`[nn]_coverage.py`): Responsible for creating the classification-maps, calculating the localization of them and calculating the coverage of each layer of the network.
  
There's also `layer_selection_delta_auc.py` and `layer_selection_coverage.py` files that are responsible for taking the best layers of each network based on the best ∇AUC policy and coverage, respectively.

# Running
To obtain the classification-map you should run in the following order:
1)

