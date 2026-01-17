import sys
from pathlib import Path as Path
sys.path.insert(0, (Path.home()/'repos/peepholelib').as_posix())
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# python stuff
from time import time
from functools import partial
import random


# torch stuff
import torch
import torchvision
from cuda_selector import auto_cuda

###### Our stuff

# Model
from peepholelib.models.model_wrap import ModelWrap 

# datasets
from peepholelib.datasets.cifar100 import Cifar100
from peepholelib.datasets.parsedDataset import ParsedDataset 

# peepholes
from peepholelib.peepholes.parsers import trim_corevectors
from peepholelib.peepholes.classifiers.tgmm import GMM as tGMM 
from peepholelib.peepholes.peepholes import Peepholes
from peepholelib.utils.viz_empp import *
from peepholelib.utils.localization import *
from peepholelib.utils.gini_index import *
from peepholelib.utils.get_samples import *
from peepholelib.plots.conceptograms import plot_conceptogram 

from layer_selection_delta_auc import delta_auc_lolo as layer_importance, topk_layers_by_delta_auc as topk_layers 


if __name__ == "__main__":
        use_cuda = torch.cuda.is_available()
        device = torch.device(auto_cuda('utilization')) if use_cuda else torch.device("cpu")
        print(f"Using {device} device")

        #--------------------------------
        # Directories definitions
        #--------------------------------
        cifar_path = '/srv/newpenny/dataset/CIFAR100'
        ds_path = Path('/srv/newpenny/XAI/CN/mobilenet_data')

        # model parameters
        seed = 29
        bs = 512
        n_threads = 1

        model_dir = '/srv/newpenny/XAI/models'
        model_name = 'CN_model=mobilenet_v2_dataset=CIFAR100_optim=Adam_scheduler=RoP_lr=0.001_factor=0.1_patience=5.pth'
        
        drill_path = Path.cwd()/'/srv/newpenny/XAI/CN/mobilenet_data/drillers_all/drillers_100'
        drill_name = 'classifier'

        phs_path = Path.cwd()/'/srv/newpenny/XAI/CN/mobilenet_data/peepholes_all/peepholes_100'
        phs_name = 'peepholes'

        plots_path = Path.cwd()/'temp_plots/coverage/'
        
        verbose = True 
        
        target_layers = [ 'features.1.conv.0.0', 'features.1.conv.1','features.2.conv.0.0','features.2.conv.1.0','features.2.conv.2',
        'features.3.conv.0.0', 'features.3.conv.1.0', 'features.3.conv.2',
        'features.4.conv.0.0', 'features.4.conv.1.0', 'features.4.conv.2',
        'features.5.conv.0.0', 'features.5.conv.1.0', 'features.5.conv.2',
        'features.6.conv.0.0','features.6.conv.1.0', 'features.6.conv.2',
        'features.7.conv.0.0', 'features.7.conv.1.0','features.7.conv.2',
        'features.8.conv.0.0', 'features.8.conv.1.0', 'features.8.conv.2',
        'features.9.conv.0.0', 'features.9.conv.1.0', 'features.9.conv.2',  
        'features.10.conv.0.0', 'features.10.conv.1.0', 'features.10.conv.2',
        'features.11.conv.0.0', 'features.11.conv.1.0', 'features.11.conv.2',
        'features.12.conv.0.0', 'features.12.conv.1.0',  'features.12.conv.2',
        'features.13.conv.0.0', 'features.13.conv.1.0', 'features.13.conv.2',
        'features.14.conv.0.0', 'features.14.conv.1.0', 'features.14.conv.2',
        'features.15.conv.0.0', 'features.15.conv.1.0', 'features.15.conv.2',
        'features.16.conv.0.0', 'features.16.conv.1.0', 'features.16.conv.2', 
        'features.17.conv.0.0', 'features.17.conv.1.0', 'features.17.conv.2',
        'features.18.0', 'classifier.1',
               ]

        # worst ones
        # target_layers = ['features.1.conv.0.0','features.4.conv.1.0','features.4.conv.2', 'features.7.conv.2','features.8.conv.0.0',
        #         'features.8.conv.2','features.9.conv.0.0', 'features.11.conv.1.0',
        #         'features.12.conv.1.0','features.13.conv.2' ]

        # best auc
        # target_layers = ['features.1.conv.1','features.2.conv.0.0', 'features.3.conv.1.0', 'features.5.conv.1.0', 'features.6.conv.1.0','features.8.conv.1.0',
        # 'features.17.conv.1.0', 'features.17.conv.2', 'features.18.0', 'classifier.1']

        # worst auc
        # target_layers = ['features.11.conv.1.0', 'features.11.conv.2', 'features.14.conv.1.0', 'features.14.conv.2', 'features.15.conv.0.0',  'features.15.conv.1.0',
        # 'features.15.conv.2', 'features.16.conv.0.0', 'features.16.conv.1.0', 'features.16.conv.2']

        # best coverage (threshold =0.7-0.89)
        target_layers = ['features.2.conv.0.0','features.3.conv.2','features.5.conv.1.0','features.6.conv.1.0','features.8.conv.1.0',
        'features.9.conv.1.0','features.17.conv.1.0','features.17.conv.2','features.18.0','classifier.1']

        loaders = ['CIFAR100-train', 'CIFAR100-val', 'CIFAR100-test']

        #--------------------------------
        # Model 
        #--------------------------------
    
        nn = torchvision.models.mobilenet_v2(pretrained=True)

        n_classes = len(Cifar100.get_classes(meta_path = Path(cifar_path)/'cifar-100-python/meta')) 

        model = ModelWrap(
                model = nn,
                device = device
                )
                                                
        model.update_output(
                output_layer = 'classifier.1', 
                to_n_classes = n_classes,
                overwrite = True 
                )
                                                
        model.load_checkpoint(
                name = model_name,
                path = model_dir,
                verbose = verbose
                )
                                                
        model.set_target_modules(
                target_modules = target_layers,
                verbose = verbose
                )
        
        #--------------------------------
        # Dataset
        #--------------------------------
        
        datasets = ParsedDataset(
                path = ds_path,
                )
                
        #--------------------------------
        # Peepholes
        #--------------------------------

        cv_parsers = {}
        feature_sizes = {}
        for layer in target_layers:

                if layer == "classifier.1":
                        features_cv_dim = 100
                else:
                        features_cv_dim = 300
                cv_parsers[layer] = partial(trim_corevectors,
                        module = layer,
                        cv_dim = features_cv_dim)
                feature_sizes[layer] = features_cv_dim

        peepholes = Peepholes(
                path = phs_path,
                name = phs_name,
                device = device
                )

        with datasets as ds, peepholes as ph:

                ds.load_only(
                        loaders = loaders,
                        verbose = verbose
                        )
                        
                ph.load_only(
                        loaders = loaders,
                        verbose = verbose 
                        )
                
                ### Classification-map ###
                
                plot_conceptogram(path = Path.cwd()/'temp_plots/conceptos/mobilenet',
                        name='low_local_not_conf', 
                        datasets=ds,
                        peepholes=ph,
                        loaders=['CIFAR100-test'],
                        target_modules=target_layers,
                        samples=[1674],
                        classes =Cifar100.get_classes(meta_path = Path(cifar_path)/'cifar-100-python/meta'),
                        )
                
                ### Localization ###

                out = localization_from_peepholes(phs=ph, 
                        ds=ds, 
                        ds_key="CIFAR100-test", 
                        target_modules=target_layers, 
                        plot = True,
                        save_dir = plots_path)


                results = ds._dss["CIFAR100-test"]["result"]
                means = localization_means(Ls=out["Ls"], results=results)
                print(means)

                ### Coverage for each layer ###
                
                drillers = {}
                for peep_layer in target_layers:
                        drillers[peep_layer] = tGMM(
                                path=drill_path,
                                name=f"classifier.{peep_layer}",  
                                label_key = 'label',
                                nl_classifier=100,
                                nl_model=n_classes,
                                n_features=feature_sizes[peep_layer],
                                parser=cv_parsers[peep_layer],

                                device=device
                        )

                for drill_key, driller in drillers.items():
                        if driller._empp_file.exists():
                                print(f'Loading Classifier for {drill_key}')
                                driller.load()
                        else:
                                print(f'No Classifier found for {drill_key} at {driller._empp_file}')

                plot_empp_posteriors(drillers=drillers, save_dir=drill_path)
                coverage = empp_coverage_scores(drillers=drillers, threshold=0.9)

              