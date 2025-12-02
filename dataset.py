from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import numpy as np

def make_2d_binary(n_samples=1000, random_state=42):
    X, y = make_classification(n_samples=n_samples, n_features=2, n_redundant=0,
                               n_clusters_per_class=1, n_classes=2, class_sep=1.2,
                               random_state=random_state)
    return X, y

def get_data(test_size=0.2, random_state=42):
    X, y = make_2d_binary(n_samples=1200, random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size,
                                                        random_state=random_state, stratify=y)
    return X_train, X_test, y_train, y_test
