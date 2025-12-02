import os
import numpy as np
from dataset import get_data
from inhouse import LogisticRegressionGD
import oob
import visualize
import metrics_plot

RESULTS = "results"
MODELS = "models"
REPORTS = "reports"
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)

def floatify(x):
    try:
        return float(x)
    except:
        return x

def main():
    X_train, X_test, y_train, y_test = get_data()
    # save some visuals
    visualize.scatter_data(np.vstack([X_train, X_test]), np.hstack([y_train, y_test]), os.path.join(RESULTS, "dataset_scatter.png"))
    visualize.plot_hist_class_distribution(np.hstack([y_train, y_test]), os.path.join(RESULTS, "class_distribution.png"))

    # --- in-house classifier ---
    inhouse = LogisticRegressionGD(lr=0.5, epochs=2000, verbose=False)
    inhouse.fit(X_train, y_train)
    y_pred_in = inhouse.predict(X_test)
    proba_in = inhouse.predict_proba(X_test)[:,1]
    inhouse.save(os.path.join(MODELS, "inhouse_logreg.json"))
    metrics_plot.plot_confusion_matrix(y_test, y_pred_in, os.path.join(RESULTS, "cm_inhouse.png"))
    metrics_plot.save_classification_report(y_test, y_pred_in, os.path.join(REPORTS, "report_inhouse.txt"))
    auc_in = metrics_plot.plot_roc_binary(y_test, proba_in, os.path.join(RESULTS, "roc_inhouse.png"))
    visualize.plot_decision_boundary(lambda X: inhouse.predict_proba(X), np.vstack([X_train, X_test]), np.hstack([y_train, y_test]), os.path.join(RESULTS, "db_inhouse.png"))

    # --- out-of-box classifiers ---
    svm = oob.train_svm(X_train, y_train)
    oob.save_model(svm, os.path.join(MODELS, "svm.pkl"))
    y_pred_svm = svm.predict(X_test)
    proba_svm = svm.predict_proba(X_test)[:,1]
    metrics_plot.plot_confusion_matrix(y_test, y_pred_svm, os.path.join(RESULTS, "cm_svm.png"))
    metrics_plot.save_classification_report(y_test, y_pred_svm, os.path.join(REPORTS, "report_svm.txt"))
    auc_svm = metrics_plot.plot_roc_binary(y_test, proba_svm, os.path.join(RESULTS, "roc_svm.png"))
    visualize.plot_decision_boundary(lambda X: svm.predict_proba(X), np.vstack([X_train, X_test]), np.hstack([y_train, y_test]), os.path.join(RESULTS, "db_svm.png"))

    rf = oob.train_rf(X_train, y_train)
    oob.save_model(rf, os.path.join(MODELS, "rf.pkl"))
    y_pred_rf = rf.predict(X_test)
    proba_rf = rf.predict_proba(X_test)[:,1]
    metrics_plot.plot_confusion_matrix(y_test, y_pred_rf, os.path.join(RESULTS, "cm_rf.png"))
    metrics_plot.save_classification_report(y_test, y_pred_rf, os.path.join(REPORTS, "report_rf.txt"))
    auc_rf = metrics_plot.plot_roc_binary(y_test, proba_rf, os.path.join(RESULTS, "roc_rf.png"))
    visualize.plot_decision_boundary(lambda X: rf.predict_proba(X), np.vstack([X_train, X_test]), np.hstack([y_train, y_test]), os.path.join(RESULTS, "db_rf.png"))

    nb = oob.train_nb(X_train, y_train)
    oob.save_model(nb, os.path.join(MODELS, "nb.pkl"))
    y_pred_nb = nb.predict(X_test)
    proba_nb = nb.predict_proba(X_test)[:,1]
    metrics_plot.plot_confusion_matrix(y_test, y_pred_nb, os.path.join(RESULTS, "cm_nb.png"))
    metrics_plot.save_classification_report(y_test, y_pred_nb, os.path.join(REPORTS, "report_nb.txt"))
    auc_nb = metrics_plot.plot_roc_binary(y_test, proba_nb, os.path.join(RESULTS, "roc_nb.png"))
    visualize.plot_decision_boundary(lambda X: nb.predict_proba(X), np.vstack([X_train, X_test]), np.hstack([y_train, y_test]), os.path.join(RESULTS, "db_nb.png"))

    # --- summary ---
    summary = {
        "inhouse_auc": floatify(auc_in),
        "svm_auc": floatify(auc_svm),
        "rf_auc": floatify(auc_rf),
        "nb_auc": floatify(auc_nb)
    }
    with open(os.path.join(REPORTS, "summary.json"), "w") as f:
        import json
        json.dump(summary, f, indent=2)
    print("Done. Results in:", RESULTS)

if __name__ == "__main__":
    main()
