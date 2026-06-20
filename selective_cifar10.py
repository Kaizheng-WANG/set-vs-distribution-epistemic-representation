import numpy as np
import pickle
import pandas as pd
import torch
import os
import warnings
from sklearn.metrics import balanced_accuracy_score


ROOT_PATH = '/staging/leuven/stg_00190/UB_Results/cifar10/strong/'


########################################################################
def b_acc_cal(out_sm, label):

    preds = np.argmax(out_sm, axis=1)
    balanced_acc = balanced_accuracy_score(label, preds)
    return balanced_acc


########################################################################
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
            selected_index = eu_index[int(samples * d):]

            probs_selected = probs[selected_index]
            y_selected = y[selected_index]

            bACC_save.append(b_acc_cal(probs_selected, y_selected))

    auc = np.trapz(np.array(bACC_save), rate)

    return np.array(bACC_save), auc


########################################################################
def save_df_results(base_folder, df, df_name):

    if not os.path.exists(base_folder):
        os.makedirs(base_folder)

    name = base_folder + df_name + '.csv'
    df.to_csv(name, index=False)


########################################################################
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

    #
    df_results = []

    for method in METHOD_PATHs.keys():

        for measure in MEASUREs:

            for version_index in range(10):

                if measure in ('entropy', 'variance', 'distance'):
                    ESTIMATE_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index) + '/bayes_uncertainty/' + measure
                    PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index)
                else:
                    ESTIMATE_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index) + '/credal_uncertainty/' + measure
                    PRED_PATH = ROOT_PATH + METHOD_PATHs[method] + str(version_index)

                # Load uncertainty
                with open(ESTIMATE_PATH + '/CIFAR10_uncertainty', 'rb') as f:
                    id_estimates = pickle.load(f)

                # Load predictions
                if method != 'de':
                    pred_location_id = PRED_PATH + '/predictions/CIFAR10/test_ood_final.preds'
                    preds_id = torch.load(pred_location_id)
                    probs_id = preds_id['softmax'].detach().cpu().numpy()
                    y_id = preds_id['label'].detach().cpu().numpy()
                else:
                    with open(PRED_PATH + '/predictions/CIFAR10/test_ood_final_preds', 'rb') as f:
                        preds_id = pickle.load(f)
                    probs_id = preds_id['softmax']
                    y_id = preds_id['label'][0]

                # Calculate AUC
                bACC_id, auc_id = selective_rejection(
                    probs_id,
                    id_estimates['EU'],
                    y_id
                )

                # 
                df_results.append({
                    "method": method,
                    "measure": measure,
                    "version_index": version_index,
                    "auc_id": auc_id
                })

                # 
                eval_full_path = ROOT_PATH + '/selective/' + method
                if not os.path.exists(eval_full_path):
                    os.makedirs(eval_full_path)

                with open(
                    eval_full_path + '/' + method + '_' + measure + '_bACCs_id_v' + str(version_index),
                    'wb'
                ) as file:
                    pickle.dump(bACC_id, file)

    # 🔥
    df_results = pd.DataFrame(df_results)

    # 🔥 
    save_df_results(
        ROOT_PATH + '/selective/',
        df_results,
        'auc_id_all_versions'
    )

    print('Evaluation Finished!!')


########################################################################
if __name__ == "__main__":
    main()
