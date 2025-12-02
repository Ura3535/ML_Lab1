import numpy as np
import json
import os

class LogisticRegressionGD:
    def __init__(self, lr=0.1, epochs=1000, verbose=False):
        self.lr = lr
        self.epochs = epochs
        self.verbose = verbose
        self.w = None
        self.b = 0.0

    def _sigmoid(self, z):
        return 1. / (1. + np.exp(-z))

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        for epoch in range(self.epochs):
            z = X.dot(self.w) + self.b
            p = self._sigmoid(z)
            error = p - y
            grad_w = (1.0 / n) * X.T.dot(error)
            grad_b = (1.0 / n) * error.sum()
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
            if self.verbose and (epoch % (self.epochs // 10 + 1) == 0):
                loss = -np.mean(y * np.log(p + 1e-12) + (1-y) * np.log(1-p + 1e-12))
                print(f"Epoch {epoch}/{self.epochs}, loss={loss:.4f}")

    def predict_proba(self, X):
        z = X.dot(self.w) + self.b
        p = self._sigmoid(z)
        return np.vstack([1-p, p]).T  # shape (n,2) columns: P(class0), P(class1)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:,1] >= threshold).astype(int)

    def save(self, path):
        data = {"w": self.w.tolist(), "b": float(self.b)}
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path):
        with open(path, "r") as f:
            d = json.load(f)
        self.w = np.array(d["w"])
        self.b = float(d["b"])
