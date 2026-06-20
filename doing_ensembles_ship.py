import pickle
import numpy as np
import argparse
import os
import torch

####################################
####### Evaluation Settings  #######
####################################
def parse_config(config_str):
    config = {}
    for item in config_str.split(','):
        key, value = item.split('=')
        value = value.strip().strip("'\"")  # To remove extra spaces and quotes
        config[key.strip()] = value
    return config

parser = argparse.ArgumentParser(description='Process some configuration.')
parser.add_argument('--config', type=str, required=True, 
                    help="Comma-separated list of key=value pairs for configuration, e.g., Method='de', Version=0")
args = parser.parse_args()
config = parse_config(args.config)

## Extract Experiment Settings
method = config.get('Method', 'de')
version_index = int(config.get('Version', 0))

print(f'Chosen Method: {method }; Version: {version_index}')


def main():
    global method
    global version_index

    ROOT_PATH = '/staging/leuven/stg_00190/UB_Results/ship_image/strong/'
    
    METHOD_PATHs = {
        'de': 'de/version_',
    }


    with open('five_ensembles_m10', 'rb') as f:
        five_ensemble_index = pickle.load(f)

    sample_names = ['id', 
        'ood_smd_ssave',
        'contrast_1', 'contrast_3', 'contrast_5', 
        'contrast_raindrop_1', 'contrast_raindrop_3', 'contrast_raindrop_5',
        'frost_1', 'frost_3', 'frost_5',
        'frost_fog_1', 'frost_fog_3', 'frost_fog_5',
        'gaussian_noise_1', 'gaussian_noise_3', 'gaussian_noise_5',
        'gaussian_noise_contrast_1', 'gaussian_noise_contrast_3', 'gaussian_noise_contrast_5',
        ]

    PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index) + '/predictions/'


    indices = five_ensemble_index[str(version_index)]
    for sample_name in sample_names:
        full_probs = []
        y = []
        for index in indices:
            # Load predictions
            if sample_name=='id':
                pred_location = ROOT_PATH + 'resnet/version_'  + str(index) + '/predictions/test_' + sample_name + '_final.preds'
            else:
                pred_location = ROOT_PATH + 'resnet/version_'  + str(index) + '/predictions/' + sample_name + '/' + 'test_ood_final.preds'

            preds = torch.load(pred_location)
            y.append(preds['label'].detach().cpu().numpy())
            full_probs.append(preds['softmax'].detach().cpu().numpy())

        probs_upper = np.max(np.stack(full_probs), axis=0)
        probs_lower = np.min(np.stack(full_probs), axis=0)
        probs_mean = np.mean(np.stack(full_probs), axis=0)

        de_preds = {"label": y, "full_probs": np.stack(full_probs), "softmax": probs_mean}
        credal_wrapper = {"probs_upper": probs_upper, "probs_lower": probs_lower, "label": y, "softmax": probs_mean}

        if sample_name=='id':
            FINAL_PRED_PATH = PRED_PATH
        else:
            FINAL_PRED_PATH = PRED_PATH + '/' + sample_name + '/'

        if not os.path.exists(FINAL_PRED_PATH):
            os.makedirs(FINAL_PRED_PATH)

        # Save credal predictions
        if sample_name=='id':       
            with open(FINAL_PRED_PATH + '/' + 'test_' + sample_name + '_final_preds_credal', 'wb') as file:
                pickle.dump(credal_wrapper, file)
            with open(FINAL_PRED_PATH + '/' + 'test_' + sample_name + '_final_preds', 'wb') as file:
                pickle.dump(de_preds, file)
        else:
            with open(FINAL_PRED_PATH + '/' + 'test_ood_final_preds_credal', 'wb') as file:
                pickle.dump(credal_wrapper, file)   
            with open(FINAL_PRED_PATH + '/' + 'test_ood_final_preds', 'wb') as file:
                pickle.dump(de_preds, file)   

if __name__ == "__main__":
    main()
