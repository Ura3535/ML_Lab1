import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import os

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def scatter_data(X, y, save_path):
    ensure_dir(os.path.dirname(save_path) or ".")
    plt.figure(figsize=(6,6))
    plt.scatter(X[:,0], X[:,1], c=y, cmap='coolwarm', edgecolor='k', s=30, alpha=0.8)
    plt.title("2D dataset")
    plt.xlabel("x1"); plt.ylabel("x2")
    plt.grid(True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

def plot_decision_boundary(model_predict_proba, X, y, save_path, grid_res=200, cmap='coolwarm'):
    ensure_dir(os.path.dirname(save_path) or ".")
    x_min, x_max = X[:,0].min()-0.5, X[:,0].max()+0.5
    y_min, y_max = X[:,1].min()-0.5, X[:,1].max()+0.5
    xx, yy = np.meshgrid(np.linspace(x_min,x_max,grid_res), np.linspace(y_min,y_max,grid_res))
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = model_predict_proba(grid)[:,1]  # probability of class 1
    Z = probs.reshape(xx.shape)
    plt.figure(figsize=(8,6))
    plt.contourf(xx, yy, Z, levels=20, cmap='RdBu', alpha=0.6)
    plt.scatter(X[:,0], X[:,1], c=y, cmap=cmap, edgecolor='k', s=30)
    plt.colorbar(label='P(class=1)')
    plt.title("Decision boundary (probability)")
    plt.xlabel("x1"); plt.ylabel("x2")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

def plot_hist_class_distribution(y, save_path):
    ensure_dir(os.path.dirname(save_path) or ".")
    plt.figure(figsize=(6,4))
    classes, counts = np.unique(y, return_counts=True)
    plt.bar(classes.astype(str), counts, color=['#3498db','#e74c3c'])
    plt.title("Class distribution")
    plt.xlabel("Class"); plt.ylabel("Count")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
