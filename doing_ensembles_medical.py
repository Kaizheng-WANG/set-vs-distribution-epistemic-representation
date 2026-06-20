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

    ROOT_PATH = '/staging/leuven/stg_00190/UB_Results/Cam17_final/strong/'
    
    METHOD_PATHs = {
        'de': 'de/version_',
    }

    with open('five_ensembles_m10', 'rb') as f:
        five_ensemble_index = pickle.load(f)
    sample_names = ['ood']
    PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index)

    indices = five_ensemble_index[str(version_index)]
    for name in sample_names:
        full_probs = []
        y = []
        for index in indices:
            pred_location = ROOT_PATH + 'resnet/version_'  + str(index) + '/predictions/test_' + name + '_final.preds'
            preds = torch.load(pred_location)
            y.append(preds['label'].detach().cpu().numpy())
            full_probs.append(preds['softmax'].detach().cpu().numpy())

        probs_mean = np.mean(np.stack(full_probs), axis=0)

        de_preds = {"label": y, "full_probs": np.stack(full_probs), "softmax": probs_mean}

        if not os.path.exists(PRED_PATH + '/predictions/'):
            os.makedirs(PRED_PATH + '/predictions/')

        # Save ensemble predictions
        with open(PRED_PATH + '/predictions/' + 'test_' + name + '_final_preds', 'wb') as file:
            pickle.dump(de_preds, file)


       
if __name__ == "__main__":
    main()
