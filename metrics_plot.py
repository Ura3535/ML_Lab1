import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
import os

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def plot_roc_binary(y_test, y_score, save_path):
    ensure_dir(os.path.dirname(save_path) or ".")
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,6))
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0,1],[0,1],'k--', alpha=0.5)
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('ROC curve (binary)')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    return roc_auc

def plot_confusion_matrix(y_true, y_pred, save_path):
    ensure_dir(os.path.dirname(save_path) or ".")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion matrix")
    plt.colorbar()
    ticks = np.arange(len(np.unique(y_true)))
    plt.xticks(ticks, ticks); plt.yticks(ticks, ticks)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i,j]), ha='center', va='center', color='white' if cm[i,j]>cm.max()/2 else 'black')
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

def save_classification_report(y_true, y_pred, save_path):
    ensure_dir(os.path.dirname(save_path) or ".")
    report = classification_report(y_true, y_pred)
    with open(save_path, "w") as f:
        f.write(report)
