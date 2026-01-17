import sys
from pathlib import Path as Path
sys.path.insert(0, (Path.home()/'repos/peepholelib').as_posix())

# our stuff
from peepholelib.models.model_wrap import ModelWrap 
from peepholelib.datasets.functional.parsers import from_dataset
from peepholelib.datasets.parsedDataset import ParsedDataset 
from peepholelib.datasets.functional.transforms import mobilenet_v2 as ds_transform 

from peepholelib.datasets.cifar100 import Cifar100

# other stuff
import torchvision
from cuda_selector import auto_cuda
import torch

    
if __name__ == "__main__":
        cifar_path = '/srv/newpenny/dataset/CIFAR100'
        ds_path = Path('/srv/newpenny/XAI/CN/mobilenet_data/cifar100')

        model_dir = '/srv/newpenny/XAI/models'
        model_name = 'CN_model=mobilenet_v2_dataset=CIFAR100_optim=Adam_scheduler=RoP_lr=0.001_factor=0.1_patience=5.pth'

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
        
        nn = torchvision.models.mobilenet_v2(pretrained=True)
        n_classes = 100
        model = ModelWrap(
                model = nn,
                device = device
                )                       
                                        
        #--------------------------------
        # Datasets 
        #--------------------------------
        # original datasets
        dss = {
                'CIFAR100': Cifar100(
                        path = cifar_path,
                        transform = ds_transform,
                        seed = seed
                        ),
        }


        dss_parsers = {'CIFAR100': from_dataset}

        #######################
        # parsing datasets
        #######################
        
        # parse the original datasets into ds_path
        ParsedDataset.parse_ds(
                save_path = ds_path,
                model = model,
                datasets = dss,
                ds_parsers = dss_parsers, 
                batch_size = bs,
                n_threads = n_threads,
                verbose = verbose,
                )
        
        