import sys
from pathlib import Path as Path
sys.path.insert(0, (Path.home()/'repos/peepholelib').as_posix())

# our stuff
from peepholelib.models.model_wrap import ModelWrap 

from peepholelib.datasets.cifar100 import Cifar100
from peepholelib.datasets.functional.parsers import from_dataset
from peepholelib.datasets.parsedDataset import ParsedDataset 
from peepholelib.datasets.functional.transforms import vgg16_cifar100 as ds_transform 

# other stuff
import torchvision
from torchvision.models import vgg16
from cuda_selector import auto_cuda
import torch

    
if __name__ == "__main__":
    cifar_path = '/srv/newpenny/dataset/CIFAR100'
    ds_path = Path('/srv/newpenny/XAI/CN/vgg_data/cifar100')


    use_cuda = torch.cuda.is_available()
    device = torch.device(auto_cuda('utilization')) if use_cuda else torch.device("cpu")
    print(f"Using {device} device")

    verbose = True 
    seed = 29
    bs = 256+128
    n_threads = 1

    #--------------------------------
    # Model 
    #--------------------------------
    
    nn = vgg16()
    n_classes = 100
    model = ModelWrap(
            model = nn,
            device = device
            )
                                            
                                
    #--------------------------------
    # Datasets 
    #--------------------------------
    # original datasets
    _dss = {
            'CIFAR100': Cifar100(
                path = cifar_path,
                transform = ds_transform,
                seed = seed
                ),
            }

    _dss_parsers = {'CIFAR100': from_dataset}


    #######################
    # parsing datasets
    #######################
    
    # parse the original datasets into ds_path
    ParsedDataset.parse_ds(
            save_path = ds_path,
            model = model,
            datasets = _dss,
            ds_parsers = _dss_parsers, 
            batch_size = bs,
            n_threads = n_threads,
            verbose = verbose
            )
    
    