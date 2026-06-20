import pickle
import numpy as np
import torch
import argparse
from uncertainty_measures.bayes_uncertainty import *
from uncertainty_measures.credal_uncertainty import *
import time
import os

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
                    help="Comma-separated list of key=value pairs for configuration, e.g., Method='mimo', Version=0, Type='bayes', Measure='entropy', Data='id'")
args = parser.parse_args()
config = parse_config(args.config)

## Extract Experiment Settings
method = config.get('Method', 'mimo')
version_index = int(config.get('Version', 0))
uncertainy_type = config.get('Type', 'bayes')
measure = config.get('Measure', 'entropy')
dataset = config.get('Data', 'id')

ROOT_PATH = '/staging/leuven/stg_00190/UB_Results/fmnist/strong/'

METHOD_PATHs = {
        'de': 'de/version_',
        'packed': 'packedEnsemble/version_',
        'masked': 'maskedEnsemble/version_',
        'batched': 'batchEnsemble/version_',
        'svi': 'svi/version_',
        'mcdo': 'mcdo/version_'
    }

MEASUREs = {
    'entropy': classical_entropy,
    'variance': label_wise_variance,
    'distance': wasserstein_distance,
    'GH': compute_gh_measure,
    'gen_entropy': min_max_entropy_calculation_avg,
    'mmi': mmi_calculation,
}

def uncertainty_estimation(dataset):
    global method
    global version_index
    global uncertainy_type
    global measure

    PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index)
    measure_fun = MEASUREs[measure]

    if uncertainy_type == 'bayes':
        # Load predictions
        if method not in ('de'):
            if dataset == 'id':
                pred_location = PRED_PATH + '/predictions/test_' + dataset + '_final.preds'
            else:
                pred_location = PRED_PATH + '/predictions/' + dataset + '/test_ood_final.preds'    
            preds = torch.load(pred_location)
            full_probs = preds['full_probs'].detach().cpu().numpy()
        else:
            if dataset == 'id':
                with open(PRED_PATH + '/predictions/test_' + dataset + '_final_preds', 'rb') as f:
                    preds = pickle.load(f)
            else:
                with open(PRED_PATH + '/predictions/' + dataset + '/test_ood_final_preds', 'rb') as f:
                    preds = pickle.load(f)                
            full_probs = preds['full_probs']

        uncertainty = measure_fun(full_probs)

    elif uncertainy_type == 'credal':
        if dataset == 'id':
            with open(PRED_PATH + '/predictions/test_' + dataset + '_final_preds_credal', 'rb') as f:
                preds = pickle.load(f)
        else:
            with open(PRED_PATH + '/predictions/' + dataset + '/test_ood_final_preds_credal', 'rb') as f:
                preds = pickle.load(f)      
        probs_upper = preds['probs_upper']
        probs_lower = preds['probs_lower']
        if measure == 'gen_entropy':
            probs_mean = preds['softmax']
            uncertainty = measure_fun(probs_lower, probs_upper, probs_mean)
        else:
            uncertainty = measure_fun(probs_lower, probs_upper)
    else:
        raise ValueError(f"Invalid Uncertainty Type")
    

    return uncertainty   


def main():
    global method
    global version_index
    global uncertainy_type
    global measure
    global dataset
   
    result = uncertainty_estimation(dataset)
 
    eval_full_path = ROOT_PATH + METHOD_PATHs[method] + str(version_index) + '/' + uncertainy_type + '_uncertainty/' + measure
    if not os.path.exists(eval_full_path):
        os.makedirs(eval_full_path)
    
    # Save test history
    with open(eval_full_path + '/' + dataset  + '_uncertainty', 'wb') as file:
        pickle.dump(result, file)

if __name__ == "__main__":
    main()
