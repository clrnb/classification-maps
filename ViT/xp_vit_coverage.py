import sys
from pathlib import Path as Path
sys.path.insert(0, (Path.home()/'repos/peepholelib').as_posix())
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# python stuff
from functools import partial

# torch stuff
import torch
from cuda_selector import auto_cuda
import torchvision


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
from calculate_layer_importance import delta_auc_lolo as layer_importance, topk_layers_by_delta_auc as topk_layers 


def get_st_list(state_dict):
    '''
    Return a clean list of the layers of the model

    Args:
    - state_dict: state dict of the model
    '''
    state_dict_list = list(state_dict)

    # remove .weight and .bias from the strings in the state_dict list
    st_clean = [s.replace(".bias", "").replace(".weight", "") for s in state_dict]
    filtered_layers = [layer for layer in st_clean if 'mlp.0' in layer or 
                                                'mlp.3' in layer or 
                                                'heads' in layer]
    return filtered_layers


if __name__ == "__main__":
        use_cuda = torch.cuda.is_available()
        device = torch.device(auto_cuda('utilization')) if use_cuda else torch.device("cpu")
        torch.cuda.empty_cache()

        #device = torch.device("cpu")
        print(f"Using {device} device")

        #--------------------------------
        # Directories definitions
        #--------------------------------
        cifar_path = '/srv/newpenny/dataset/CIFAR100'
        ds_path = Path('/srv/newpenny/XAI/generated_data/TPAMI/parsed_datasets/CIFAR100_ViT')

        # model parameters
        seed = 29
        bs = 512
        n_threads = 1
        model_dir = Path('/srv/newpenny/XAI/models')
        model_name = 'SV_model=vit_b_16_dataset=CIFAR100_augment=True_optim=SGD_scheduler=LROnPlateau_withInfo.pth'        

        drill_path = Path('/srv/newpenny/XAI/CN/vit_data/drillers_all/drillers_100')
        drill_name = 'classifier'

        phs_path =  Path('/srv/newpenny/XAI/CN/vit_data/peepholes_all/peepholes_100')
        phs_name = 'peepholes'

        plots_path = Path.cwd()/'temp_plots/coverage/'
        
        verbose = True 
                        
        loaders = ['CIFAR100-train', 'CIFAR100-val', 'CIFAR100-test']

        #--------------------------------
        # Model 
        #--------------------------------
    
        nn = torchvision.models.vit_b_16()
        n_classes = len(Cifar100.get_classes(meta_path = Path(cifar_path)/'cifar-100-python/meta')) 
        target_layers = list(dict.fromkeys(get_st_list(nn.state_dict().keys())))
        # #best
        # target_layers = ['encoder.layers.encoder_layer_7.mlp.0', 'encoder.layers.encoder_layer_8.mlp.0', 'encoder.layers.encoder_layer_8.mlp.3',
        # 'encoder.layers.encoder_layer_9.mlp.0', 'encoder.layers.encoder_layer_9.mlp.3', 'encoder.layers.encoder_layer_10.mlp.0',
        # 'encoder.layers.encoder_layer_10.mlp.3', 'encoder.layers.encoder_layer_11.mlp.0', 'encoder.layers.encoder_layer_11.mlp.3', 'heads.head']

        # worst
        # target_layers = ['encoder.layers.encoder_layer_0.mlp.3','encoder.layers.encoder_layer_1.mlp.0', 'encoder.layers.encoder_layer_1.mlp.3','encoder.layers.encoder_layer_2.mlp.0',
        # 'encoder.layers.encoder_layer_2.mlp.3','encoder.layers.encoder_layer_3.mlp.0','encoder.layers.encoder_layer_3.mlp.3', 
        # 'encoder.layers.encoder_layer_4.mlp.0','encoder.layers.encoder_layer_4.mlp.3','encoder.layers.encoder_layer_6.mlp.3']

        # 10 best auc
        # target_layers = ['encoder.layers.encoder_layer_0.mlp.0', 'encoder.layers.encoder_layer_0.mlp.3', 'encoder.layers.encoder_layer_1.mlp.0', 'encoder.layers.encoder_layer_1.mlp.3',
        # 'encoder.layers.encoder_layer_9.mlp.0', 'encoder.layers.encoder_layer_10.mlp.0', 'encoder.layers.encoder_layer_10.mlp.3',
        # 'encoder.layers.encoder_layer_11.mlp.0', 'encoder.layers.encoder_layer_11.mlp.3', 'heads.head']

        # worst delta auc
        # target_layers = ['encoder.layers.encoder_layer_4.mlp.0', 'encoder.layers.encoder_layer_5.mlp.0', 'encoder.layers.encoder_layer_5.mlp.3',
        # 'encoder.layers.encoder_layer_6.mlp.0', 'encoder.layers.encoder_layer_6.mlp.3', 'encoder.layers.encoder_layer_7.mlp.0',
        # 'encoder.layers.encoder_layer_7.mlp.3', 'encoder.layers.encoder_layer_8.mlp.0', 'encoder.layers.encoder_layer_8.mlp.3',
        # 'encoder.layers.encoder_layer_9.mlp.3']


        model = ModelWrap(
                model = nn,
                device = device
                )
                                                
        model.update_output(
                output_layer = 'heads.head', 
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

        datasets = ParsedDataset(
                path = ds_path,
                )

    #--------------------------------
    # Peepholes
    #--------------------------------

        cv_parsers = {}
        feature_sizes = {}
        for layer in target_layers:

                if layer == "heads.head":
                        features_cv_dim = 100
                else:
                        features_cv_dim = 200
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
                
                ### get best ∇AUC layers ###

                deltas = layer_importance(ds=ds, phs=peepholes,
                        loader = "CIFAR100-test",
                        target_modules=target_layers, 
                        sparce_method = "local"
                        )
                topk = topk_layers(deltas=deltas, k=10, negatives=True)

                ### Classification-map ###

                plot_conceptogram(path = Path.cwd()/'temp_plots/conceptos/vit',
                        name='low_local_not_conf', 
                        datasets=ds,
                        peepholes=ph,
                        loaders=['CIFAR100-test'],
                        target_modules=target_layers,
                        samples=[695],
                        classes = Cifar100.get_classes(meta_path = Path(cifar_path)/'cifar-100-python/meta'),
                )

                
                ### Localization ###

                out =localization_from_peepholes(phs=ph, ds=ds, ds_key="CIFAR100-test", target_modules=target_layers, plot = True,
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

                coverage = empp_coverage_scores(drillers=drillers, threshold=0.95, plot=False, save_path='/home/claranunesbarrancos/repos/XAI/src/clustering_xp/temp_plots', file_name='coverage_vgg_550clusters.png')
        