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
                    help="Comma-separated list of key=value pairs for configuration, e.g., Method='mcdo', Version=0")
args = parser.parse_args()
config = parse_config(args.config)

## Extract Experiment Settings
method = config.get('Method', 'mcdo')
version_index = int(config.get('Version', 0))

print(f'Chosen Method: {method }; Version: {version_index}')

 
def main():
    global method
    global version_index

    ROOT_PATH = '/staging/leuven/stg_00190/UB_Results/Cam17_final/strong/'
    
    METHOD_PATHs = {
        'packed': 'packedEnsemble/version_',
        'masked': 'maskedEnsemble/version_',
        'batched': 'batchEnsemble/version_',
        'svi': 'svi/version_',
        'mcdo': 'mcdo/version_'
    }
    PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index) + '/predictions/'
    CREDAL_PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index) + '/credal_predictions/'
    sample_names = ['id', 'val', 'ood']

    for i in range(5):
        # Load predictions
        pred_location = PRED_PATH + 'test_' + sample_names[i] + '_final.preds'
        preds = torch.load(pred_location)

        # Shape: Ensemble, Samples, Classes
        full_probs = preds['full_probs'].detach().cpu().numpy()
        probs_upper = np.max(full_probs, axis=0)
        probs_lower = np.min(full_probs, axis=0)

        y = preds['label'].detach().cpu().numpy()
        probs_mean = preds['softmax'].detach().cpu().numpy()

        credal_wrapper = {"probs_upper": probs_upper, "probs_lower": probs_lower, "label": y, "softmax": probs_mean}

        if not os.path.exists(CREDAL_PRED_PATH):
            os.makedirs(CREDAL_PRED_PATH)
        
        # Save credal predictions
        with open(CREDAL_PRED_PATH + '/' + 'test_' + sample_names[i] + '_final_preds', 'wb') as file:
            pickle.dump(credal_wrapper, file)


if __name__ == "__main__":
    main()
