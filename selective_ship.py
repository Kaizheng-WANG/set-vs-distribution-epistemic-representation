import numpy as np
import pickle
import pandas as pd
import torch
import os
# from torchmetrics import Accuracy
import warnings
from sklearn.metrics import balanced_accuracy_score


ROOT_PATH = '/staging/leuven/stg_00190/UB_Results/ship_image/strong/'
########################################################################
########################################################################
########################################################################
def b_acc_cal(out_sm, label):
    # return Accuracy(average="macro", num_classes=2)(out_sm, label)
    # Convert probabilities/logits to predicted class labels
    preds = np.argmax(out_sm, axis=1)

    # Calculate balanced accuracy
    balanced_acc = balanced_accuracy_score(label, preds)
    return balanced_acc

def selective_rejection(probs, eu, y):

    rate = np.arange(0, 1.05, 0.05)

    eu_index = np.argsort(eu)[::-1]

    samples = len(probs)

    bACC_save = []

    for d in rate:

        if d == 0:
            bACC_save.append(b_acc_cal(probs, y))
            
        elif d == 1:
            bACC_save.append(1.0)
            
        else:
            selected_index = eu_index[int(samples*d):]
            
            probs_selected = probs[selected_index]
            y_selected = y[selected_index]
        
            bACC_save.append(b_acc_cal(probs_selected, y_selected))
    
    auc = np.trapz(np.array(bACC_save), rate)
    
    return np.array(bACC_save), auc


def save_df_results(base_folder, df, df_name):

    name = base_folder + df_name + '.csv'
    df.to_csv(name, index=False)

def main():

    METHOD_PATHs = {
            'de': 'de/version_',
            'packed': 'packedEnsemble/version_',
            'masked': 'maskedEnsemble/version_',
            'batched': 'batchEnsemble/version_',
            'svi': 'svi/version_',
            'mcdo': 'mcdo/version_'
        }


    MEASUREs = ['entropy', 'variance', 'distance', 'GH', 'gen_entropy', 'mmi']

    df_compares = {
        'AUC-ID': pd.DataFrame(index=range(len(MEASUREs)+1), columns=range(len(METHOD_PATHs.keys())+1)),
    }
    name_list = ['methods'] + list(METHOD_PATHs.keys())

    # write item names
    for i in range(len(name_list)):
        df_compares['AUC-ID'].at[0, i] = name_list[i]

    for j in range(len(MEASUREs)):
        df_compares['AUC-ID'].at[j+1, 0] = MEASUREs[j]


    for m, method in enumerate(list(METHOD_PATHs.keys())):
            # concerning different measures
        for kk, measure in enumerate(MEASUREs):
            AUCsID = []
            AUCsOOD = []
            bACCsID = []
            bACCsOOD = []
            for version_index in range(10):
                if measure in ('entropy', 'variance', 'distance'):
                    ESTIMATE_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index) + '/bayes_uncertainty/' + measure
                    PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index) 
                else:
                    ESTIMATE_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index) + '/credal_uncertainty/' + measure
                    PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index)

                with open(ESTIMATE_PATH + '/id_uncertainty', 'rb') as f:
                    id_estimates = pickle.load(f)
                    
                    # Load probs and labels
                    if method not in ('de'):
                        pred_location_id = PRED_PATH + '/predictions/test_id_final.preds'
                        preds_id = torch.load(pred_location_id)
                        probs_id = preds_id['softmax'].detach().cpu().numpy()
                        y_id = preds_id['label'].detach().cpu().numpy()
                    else:
                        with open(PRED_PATH + '/predictions/test_id_final_preds', 'rb') as f:
                            preds_id = pickle.load(f)
                        probs_id = preds_id['softmax']
                        y_id = preds_id['label'][0]

                    bACC_id, auc_id = selective_rejection(probs_id, id_estimates['EU'], y_id)
                    AUCsID.append(auc_id)
                    bACCsID.append(bACC_id)
      
            # Save results to comparison table
            df_compares['AUC-ID'].at[kk+1, m+1] = f"{np.mean(AUCsID)*100:.2f} ± {np.std(AUCsID)*100:.2f}"               
        
            eval_full_path = ROOT_PATH + '/selective/' + method
            if not os.path.exists(eval_full_path):
                os.makedirs(eval_full_path)

            # Save results
            with open(eval_full_path + '/' + method + '_' + measure  + '_bACCs_id', 'wb') as file:
                pickle.dump(np.stack(bACCsID), file)
       
        

    save_df_results(ROOT_PATH + '/selective/', df_compares['AUC-ID'], 'auc_id_comparison')


    print('Evaluation Finished!!')

if __name__ == "__main__":
    main()     