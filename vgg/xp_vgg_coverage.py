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
from torchvision.models import vgg16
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
from peepholelib.plots.conceptograms import plot_conceptogram 
from peepholelib.utils.get_samples import *

from layer_selection_delta_auc import delta_auc_lolo as layer_importance, topk_layers_by_delta_auc as topk_layers 

if __name__ == "__main__":
        use_cuda = torch.cuda.is_available()
        device = torch.device(auto_cuda('utilization')) if use_cuda else torch.device("cpu")
        torch.cuda.empty_cache()

        print(f"Using {device} device")

        #--------------------------------
        # Directories definitions
        #--------------------------------
        cifar_path = '/srv/newpenny/dataset/CIFAR100'
        ds_path = '/srv/newpenny/XAI/generated_data/TPAMI/parsed_datasets/CIFAR100_VGG16'

        # model parameters
        seed = 29
        bs = 512
        n_threads = 1

        model_dir = Path('/srv/newpenny/XAI/models')
        model_name = 'LM_model=vgg16_dataset=CIFAR100_augment=True_optim=SGD_scheduler=LROnPlateau.pth'

        drill_path = Path('/srv/newpenny/XAI/CN/vgg_data/drillers_all/drillers_100')
        drill_name = 'classifier'

        phs_path =  Path('/srv/newpenny/XAI/CN/vgg_data/peepholes_all/peepholes_100')
        phs_name = 'peepholes'

        plots_path = Path.cwd()/'temp_plots/coverage/'
        
        verbose = True 

        features_cv_dim = 100

        # all
        target_layers = ['features.0', 'features.2', 'features.5', 'features.7', 'features.10', 'features.12', 'features.14', 'features.17', 'features.19', 'features.21',
                                'features.24','features.26','features.28','classifier.0','classifier.3', 
                                'classifier.6',
                        ]

        # best (0.8) 
        # target_layers = ['features.26','features.28','classifier.0','classifier.3', 'classifier.6']

        # worst
        # target_layers = ['features.0', 'features.2', 'features.5', 'features.7', 'features.10']

        # best auc
        #target_layers = ['features.0', 'features.10', 'features.17','classifier.3', 'classifier.6']
        # target_layers = ['features.0', 'features.7' ,'classifier.0','classifier.3', 'classifier.6']

        # worst auc
        #target_layers= ['features.19', 'features.21', 'features.24', 'features.26', 'features.28']

        
        loaders = ['CIFAR100-train', 'CIFAR100-val', 'CIFAR100-test']

    #--------------------------------
    # Model 
    #--------------------------------
    
        nn = vgg16()
        n_classes = len(Cifar100.get_classes(meta_path = Path(cifar_path)/'cifar-100-python/meta')) 

        model = ModelWrap(
                model = nn,
                device = device
                )
                                                
        model.update_output(
                output_layer = 'classifier.6', 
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
        cv_parsers = {
                'features.0': partial(trim_corevectors,
                        module = 'features.0', cv_dim = 64),
                'features.2': partial(trim_corevectors,
                        module = 'features.2', cv_dim = 64),
                'features.5': partial(trim_corevectors,
                        module = 'features.5', cv_dim = features_cv_dim),
                'features.7': partial(trim_corevectors,
                        module = 'features.7', cv_dim = features_cv_dim),
                'features.10': partial(trim_corevectors,
                        module = 'features.10', cv_dim = features_cv_dim),
                'features.12': partial(trim_corevectors,
                        module = 'features.12', cv_dim = features_cv_dim),
                'features.14': partial(trim_corevectors,
                        module = 'features.14', cv_dim = features_cv_dim),
                'features.17': partial(trim_corevectors,
                        module = 'features.17', cv_dim = features_cv_dim),
                'features.19': partial(trim_corevectors,
                        module = 'features.19', cv_dim = features_cv_dim),
                'features.21': partial(trim_corevectors,
                        module = 'features.21', cv_dim = features_cv_dim),
                'features.24': partial(trim_corevectors,
                        module = 'features.24', cv_dim = features_cv_dim),
                'features.26': partial(trim_corevectors,
                        module = 'features.26', cv_dim = features_cv_dim),
                'features.28': partial(trim_corevectors,
                        module = 'features.28', cv_dim = features_cv_dim),
                'classifier.0': partial(trim_corevectors,
                        module = 'classifier.0', cv_dim = features_cv_dim),
                'classifier.3': partial(trim_corevectors,
                        module = 'classifier.3', cv_dim = features_cv_dim),
                'classifier.6': partial(trim_corevectors,
                        module = 'classifier.6', cv_dim = features_cv_dim),
                }

        feature_sizes = {
                'features.0': 64, 'features.2': 64,
                'features.5': features_cv_dim, 'features.7': features_cv_dim, 'features.10': features_cv_dim,
                'features.12': features_cv_dim, 'features.14': features_cv_dim, 'features.17': features_cv_dim,
                'features.19': features_cv_dim, 'features.21': features_cv_dim, 'features.24': features_cv_dim,
                'features.26': features_cv_dim, 'features.28': features_cv_dim, 'classifier.0': features_cv_dim,
                'classifier.3': features_cv_dim, 'classifier.6': features_cv_dim,
                }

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
                
                ### Best ∇AUC layers ###
                deltas = layer_importance(ds=ds, phs=peepholes, sparse_method="gini",
                        loader = "CIFAR100-test",
                        target_modules=target_layers, 
                        )
                topk = topk_layers(deltas=deltas, k=10)

                ### Classification-map ###

                plot_conceptogram(path = Path.cwd()/'temp_plots/conceptos/vgg',
                        name='mid_local_not_conf', 
                        datasets=ds,
                        peepholes=ph,
                        loaders=['CIFAR100-test'],
                        target_modules=target_layers,
                        samples=[7405],
                        classes =Cifar100.get_classes(meta_path = Path(cifar_path)/'cifar-100-python/meta'),
                        )
                
                ### Localization ###

                out = localization_from_peepholes(phs=ph, ds=ds, ds_key="CIFAR100-test", target_modules=target_layers, plot = True,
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

                coverage = empp_coverage_scores(drillers=drillers, threshold=0.8, plot=False, save_path='/home/claranunesbarrancos/repos/XAI/src/clustering_xp/temp_plots', file_name='coverage_vgg_01.png')

              