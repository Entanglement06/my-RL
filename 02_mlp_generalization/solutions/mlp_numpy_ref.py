"""
标准参考代码：纯 NumPy 矩阵化两层神经网络 (MLP)

网络结构：
  输入 X (N, 2)
    -> 线性层 1：Z1 = X @ W1 + b1       形状 (N, H)
    -> 激活层 1：A1 = tanh(Z1)          形状 (N, H)
    -> 线性层 2：Z2 = A1 @ W2 + b2      形状 (N, 1)
    -> 概率输出：P  = sigmoid(Z2)       形状 (N, 1)，代表“猜是红点的概率”

你会发现，原本在 2.py 里要跑几秒钟的循环，用矩阵写法只要 0.05 秒！
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")  # 直接保存图片文件，避免命令行卡住弹窗
import matplotlib.pyplot as plt

# 允许从上级目录导入 data_utils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_utils import make_moons, train_val_split, standardize


def sigmoid(z):
    # 防止数值溢出，把 z 限制在 [-500, 500]
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class NumpyMLP:
    """用纯 NumPy 手写一个两层全连接神经网络。"""

    def __init__(self, in_dim=2, hidden_dim=16, seed=42):
        rng = np.random.default_rng(seed)
        # 权重初始化：除以 sqrt(in_dim)（Xavier 初始化思想），避免一开始数字太大导致 tanh 饱和
        self.W1 = rng.normal(0, 1.0 / np.sqrt(in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0, 1.0 / np.sqrt(hidden_dim), size=(hidden_dim, 1))
        self.b2 = np.zeros((1, 1))

    def forward(self, X):
        """前向传播：一次同时算 N 个样本的预测概率。"""
        self.X = X                                # (N, 2)
        self.Z1 = X @ self.W1 + self.b1           # (N, H)
        self.A1 = np.tanh(self.Z1)                # (N, H)
        self.Z2 = self.A1 @ self.W2 + self.b2     # (N, 1)
        self.P = sigmoid(self.Z2)                 # (N, 1) 预测概率
        return self.P

    def compute_loss(self, P, y, reg_lambda=0.0):
        """
        计算二元交叉熵损失 + L2 正则化惩罚项。
        P: 预测概率 (N, 1)，y: 真实标签 0 或 1 (N, 1)
        """
        eps = 1e-8  # 防止 log(0) 报错
        bce = -np.mean(y * np.log(P + eps) + (1.0 - y) * np.log(1.0 - P + eps))
        # L2 正则化：权重越大，额外扣分越多，防止死记硬背
        l2 = 0.5 * reg_lambda * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        return bce + l2

    def backward_and_update(self, y, lr=0.1, reg_lambda=0.0):
        """
        手推矩阵版反向传播 + 梯度下降更新参数。
        注意看每个矩阵的形状，保证和原参数形状一模一样！
        """
        N = len(y)

        # 1. 输出层梯度（Sigmoid + 交叉熵合并求导的结果极其简洁：就是 (预测概率 - 真实标签) / N）
        dZ2 = (self.P - y) / N                              # (N, 1)
        dW2 = self.A1.T @ dZ2 + reg_lambda * self.W2        # (H, N) @ (N, 1) -> (H, 1)
        db2 = np.sum(dZ2, axis=0, keepdims=True)            # (1, 1)

        # 2. 穿过第二层权重回到隐藏层，再穿过 tanh（导数是 1 - A1^2）
        dA1 = dZ2 @ self.W2.T                               # (N, 1) @ (1, H) -> (N, H)
        dZ1 = dA1 * (1.0 - self.A1 ** 2)                    # (N, H)

        # 3. 隐藏层参数梯度
        dW1 = self.X.T @ dZ1 + reg_lambda * self.W1         # (2, N) @ (N, H) -> (2, H)
        db1 = np.sum(dZ1, axis=0, keepdims=True)            # (1, H)

        # 4. 梯度下降：拧旋钮！
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2

    def predict(self, X):
        """概率 >= 0.5 判为红点(1)，否则判为蓝点(0)。"""
        return (self.forward(X) >= 0.5).astype(float)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))


def train_model(X_train, y_train, X_val, y_val, hidden_dim=16, lr=0.3, reg_lambda=0.005, epochs=600, seed=42):
    model = NumpyMLP(in_dim=2, hidden_dim=hidden_dim, seed=seed)
    history = {"train_loss": [], "val_loss": []}

    for _ in range(epochs):
        # 1) 训练集前向传播 & 记录训练损失
        P_train = model.forward(X_train)
        train_loss = model.compute_loss(P_train, y_train, reg_lambda=reg_lambda)

        # 2) 用训练集算梯度并更新参数
        model.backward_and_update(y_train, lr=lr, reg_lambda=reg_lambda)

        # 3) 用验证集“模拟考试”（绝对不更新参数！）
        P_val = model.forward(X_val)
        val_loss = model.compute_loss(P_val, y_val, reg_lambda=0.0)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

    return model, history


def plot_decision_boundary(ax, model, X_train, y_train, X_val, y_val, title=""):
    """把整个二维平面涂上颜色，直观看到模型画出来的分界线。"""
    x_min, x_max = X_train[:, 0].min() - 0.6, X_train[:, 0].max() + 0.6
    y_min, y_max = X_train[:, 1].min() - 0.6, X_train[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = model.forward(grid).reshape(xx.shape)

    ax.contourf(xx, yy, probs, levels=20, cmap="RdBu_r", alpha=0.6)
    ax.contour(xx, yy, probs, levels=[0.5], colors="black", linewidths=1.5)
    # 圆点 = 训练集，叉号 = 验证集
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train.ravel(), cmap="RdBu_r", edgecolors="k", s=25, label="Train")
    ax.scatter(X_val[:, 0], X_val[:, 1], c=y_val.ravel(), cmap="RdBu_r", marker="x", s=45, linewidths=1.5, label="Val")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)


def main():
    X, y = make_moons(n_samples=300, noise=0.22, seed=42)
    X_train, y_train, X_val, y_val = train_val_split(X, y, val_ratio=0.3)
    X_train, X_val = standardize(X_train, X_val)

    model, history = train_model(
        X_train, y_train, X_val, y_val,
        hidden_dim=16, lr=0.3, reg_lambda=0.005, epochs=600
    )

    train_acc = model.accuracy(X_train, y_train)
    val_acc = model.accuracy(X_val, y_val)
    print(f"训练完成！训练集准确率: {train_acc:.1%} | 验证集准确率: {val_acc:.1%}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_decision_boundary(
        ax1, model, X_train, y_train, X_val, y_val,
        title=f"Decision Boundary (Train {train_acc:.1%} | Val {val_acc:.1%})"
    )
    ax2.plot(history["train_loss"], label="Train Loss")
    ax2.plot(history["val_loss"], label="Val Loss", linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("Train vs Val Loss Curve")
    ax2.legend()
    ax2.grid(alpha=0.3)

    out_path = Path(__file__).resolve().parent.parent / "output_result.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"已保存可视化图片到：{out_path}")


if __name__ == "__main__":
    main()
