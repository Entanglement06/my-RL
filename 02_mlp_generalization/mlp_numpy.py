r"""
纯 NumPy 矩阵化两层神经网络 (mlp_numpy.py) —— 已补齐完整可运行版
"""

import numpy as np
from data_utils import make_moons, train_val_split, standardize


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class NumpyMLP:
    def __init__(self, in_dim=2, hidden_dim=16, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1.0 / np.sqrt(in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, 1))
        self.b2 = np.zeros((1, 1))

    def forward(self, X):
        self.X = X
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = np.tanh(self.Z1)
        self.Z2 = self.A1 @ self.W2 + self.b2
        self.P = sigmoid(self.Z2)
        return self.P

    def compute_loss(self, P, y, reg_lambda=0.0):
        eps = 1e-8
        bce = -np.mean(y * np.log(P + eps) + (1.0 - y) * np.log(1.0 - P + eps))
        l2 = 0.5 * reg_lambda * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        return bce + l2

    def backward_and_update(self, y, lr=0.1, reg_lambda=0.0):
        N = len(y)

        dZ2 = (self.P - y) / N
        dW2 = self.A1.T @ dZ2 + reg_lambda * self.W2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (1.0 - self.A1 ** 2)
        dW1 = self.X.T @ dZ1 + reg_lambda * self.W1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

    def accuracy(self, X, y):
        preds = (self.forward(X) >= 0.5).astype(float)
        return float(np.mean(preds == y))


if __name__ == "__main__":
    X, y = make_moons(n_samples=300, noise=0.22, seed=42)
    X_train, y_train, X_val, y_val = train_val_split(X, y, val_ratio=0.3)
    X_train, X_val = standardize(X_train, X_val)

    model = NumpyMLP(in_dim=2, hidden_dim=16, seed=42)
    for epoch in range(1, 601):
        P = model.forward(X_train)
        loss = model.compute_loss(P, y_train, reg_lambda=0.005)
        model.backward_and_update(y_train, lr=0.3, reg_lambda=0.005)
        if epoch == 1 or epoch % 120 == 0:
            print(f"第 {epoch:3d} 轮 | Train Loss = {loss:.4f} | Val Acc = {model.accuracy(X_val, y_val):.1%}")

    print(f"\n最终结果 -> 训练集准确率: {model.accuracy(X_train, y_train):.1%} | 验证集准确率: {model.accuracy(X_val, y_val):.1%}")
