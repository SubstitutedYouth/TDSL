import torch
from sklearn.metrics import roc_curve, auc

from tools.utils_FAS_MultiModal import get_err_threhold, tpr_fpr00001_function, get_err_threhold_CASIA_Replay


def performances(map_score_filename):
    # val
    with open(map_score_filename, 'r') as file:
        lines = file.readlines()
    scores = []
    labels = []
    data = []
    count = 0.0
    num_real = 0.0
    num_fake = 0.0
    for line in lines:
        count += 1
        tokens = line.split()
        score = float(tokens[0])
        label = int(tokens[1])  # label = int(tokens[1])
        scores.append(score)
        labels.append(label)
        data.append({'map_score': score, 'label': label})
        if label == 1:
            num_real += 1
        else:
            num_fake += 1

    fpr, tpr, threshold = roc_curve(labels, scores, pos_label=1)
    roc_auc = auc(fpr, tpr)
    err, best_threshold, right_index = get_err_threhold_CASIA_Replay(fpr, tpr, threshold)
    # test based on val_threshold
    type1 = len([s for s in data if s['map_score'] <= best_threshold and s['label'] == 1])
    type2 = len([s for s in data if s['map_score'] > best_threshold and s['label'] == 0])

    ACC = 1 - (type1 + type2) / count

    FRR = 1 - tpr  # FRR = 1 - TPR

    HTER = (fpr + FRR) / 2.0  # error recognition rate &  reject recognition rate

    APCER = type2 / num_fake
    BPCER = type1 / num_real
    ACER = (APCER + BPCER) / 2.0

    # TPR_FPR0001
    TPR_FPR00001 = tpr_fpr00001_function(labels, scores)

    metrics = {
        "APCER": APCER,
        "BPCER": BPCER,
        "ACER": ACER,
        "TPR_FPR00001": TPR_FPR00001,
        "ACC": ACC,
        "FRR": FRR[right_index],
        "HTER": HTER[right_index],
        "AUC": roc_auc,
    }
    return metrics
