import numpy as np
import pickle
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT_PATH = '//staging/leuven/stg_00190/UB_Results/ship_image/strong/'


def compute_auroc(id_uncertainty, ood_uncertainty):
    # In-distribution labels = 0
    bin_labels = np.zeros(id_uncertainty.shape)
    in_scores = id_uncertainty

    # OOD labels = 1
    bin_labels = np.concatenate((bin_labels, np.ones(ood_uncertainty.shape)))
    scores = np.concatenate((in_scores, ood_uncertainty))

    return roc_auc_score(bin_labels, scores)


def main():

    METHOD_PATHs = {
        'de': 'de/version_',
        'packed': 'packedEnsemble/version_',
        'masked': 'maskedEnsemble/version_',
        'batched': 'batchEnsemble/version_',
        'svi': 'svi/version_',
        'mcdo': 'mcdo/version_'
    }

    sample_names = [
        'ood_smd_ssave',
        'contrast_1', 'contrast_3', 'contrast_5',
        'contrast_raindrop_1', 'contrast_raindrop_3', 'contrast_raindrop_5',
        'frost_1', 'frost_3', 'frost_5',
        'frost_fog_1', 'frost_fog_3', 'frost_fog_5',
        'gaussian_noise_1', 'gaussian_noise_3', 'gaussian_noise_5',
        'gaussian_noise_contrast_1', 'gaussian_noise_contrast_3', 'gaussian_noise_contrast_5'
    ]

    MEASUREs = ['entropy', 'variance', 'distance', 'GH', 'gen_entropy', 'mmi']

    # 用于保存所有 methods 的 summary
    global_rows = []

    for method in METHOD_PATHs.keys():

        rows = []

        for measure in MEASUREs:

            for version_index in range(10):

                # 确定路径
                if measure in ('entropy', 'variance', 'distance'):
                    ESTIMATE_PATH = (
                        ROOT_PATH + METHOD_PATHs[method]
                        + str(version_index)
                        + '/bayes_uncertainty/' + measure
                    )
                else:
                    ESTIMATE_PATH = (
                        ROOT_PATH + METHOD_PATHs[method]
                        + str(version_index)
                        + '/credal_uncertainty/' + measure
                    )

                # 读取 ID uncertainty
                if measure in ('GH', 'mmi'):
                    id_file = ESTIMATE_PATH + '/id_uncertainty_mod'
                elif measure == 'gen_entropy' and (
                    method == 'de' or (method != 'de' and version_index > 4)
                ):
                    id_file = ESTIMATE_PATH + '/id_uncertainty_trust'
                else:
                    id_file = ESTIMATE_PATH + '/id_uncertainty'

                with open(id_file, 'rb') as f:
                    id_estimates = pickle.load(f)

                id_scores = id_estimates['EU']

                auroc_dict = {}
                other_auroc_list = []

                # 遍历所有 OOD datasets
                for sample in sample_names:

                    if measure in ('GH', 'mmi'):
                        file_path = ESTIMATE_PATH + '/' + sample + '_uncertainty_mod'
                    elif measure == 'gen_entropy' and (
                        method == 'de' or (method != 'de' and version_index > 4)
                    ):
                        file_path = ESTIMATE_PATH + '/' + sample + '_uncertainty_trust'
                    else:
                        file_path = ESTIMATE_PATH + '/' + sample + '_uncertainty'

                    with open(file_path, 'rb') as f:
                        ood_estimates = pickle.load(f)

                    ood_scores = ood_estimates['EU']

                    auroc_value = compute_auroc(id_scores, ood_scores)

                    auroc_dict[sample] = auroc_value

                    if sample != 'ood_smd_ssave':
                        other_auroc_list.append(auroc_value)

                # 计算除 ood_smd_ssave 以外的平均
                avg_other = np.mean(other_auroc_list)

                # ===== detailed 表 =====
                row = {
                    'method': method,
                    'measure': measure,
                    'version': version_index,
                    'ood_smd_ssave': auroc_dict['ood_smd_ssave'],
                    'avg_except_ood_smd_ssave': avg_other
                }

                for sample in sample_names:
                    row[sample] = auroc_dict[sample]

                rows.append(row)

                # ===== summary 表（所有 methods 汇总）=====
                global_rows.append({
                    'method': method,
                    'measure': measure,
                    'version': version_index,
                    'ood_smd_ssave': auroc_dict['ood_smd_ssave'],
                    'avg_except_ood_smd_ssave': avg_other
                })

        # 保存每个 method 的 detailed 表
        df_method = pd.DataFrame(rows)
        save_path_method = ROOT_PATH + '/ood_analysis/auroc_detailed_' + method + '.csv'
        df_method.to_csv(save_path_method, index=False)

    # 保存所有 methods 的 summary 表
    df_global = pd.DataFrame(global_rows)
    save_path_global = ROOT_PATH + '/ood_analysis/auroc_summary_all_methods.csv'
    df_global.to_csv(save_path_global, index=False)

    print("AUROC Evaluation Finished!!")


if __name__ == "__main__":
    main()
