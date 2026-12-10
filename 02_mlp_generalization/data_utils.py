"""
数据生成与预处理工具（纯 NumPy 实现，无需 sklearn）

生成一个经典的二维非线性分类数据集：“双月牙”（Two Moons）
- 蓝点（标签 0）：上半个月牙
- 红点（标签 1）：下半个月牙
- 加了一点随机噪声，用来测试模型会不会“死记硬背噪点”（过拟合）
"""

import numpy as np


def make_moons(n_samples=300, noise=0.22, seed=42):
    """生成带噪声的双月牙数据集，返回 X (N, 2) 和 y (N, 1)。"""
    rng = np.random.default_rng(seed)
    n_top = n_samples // 2
    n_bottom = n_samples - n_top

    # 上半月牙（标签 0）
    angles_top = np.linspace(0, np.pi, n_top)
    x_top = np.column_stack([np.cos(angles_top), np.sin(angles_top)])
    y_top = np.zeros((n_top, 1))

    # 下半月牙（标签 1），向右下方平移形成交错
    angles_bottom = np.linspace(0, np.pi, n_bottom)
    x_bottom = np.column_stack([1.0 - np.cos(angles_bottom), 0.5 - np.sin(angles_bottom)])
    y_bottom = np.ones((n_bottom, 1))

    X = np.vstack([x_top, x_bottom])
    y = np.vstack([y_top, y_bottom])

    # 加入随机噪声（模拟真实世界的数据抖动）
    X += rng.normal(0, noise, size=X.shape)

    # 打乱顺序
    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def train_val_split(X, y, val_ratio=0.3):
    """把数据切成“训练集（平时刷题）”和“验证集（期末考试）”。"""
    n_val = int(len(X) * val_ratio)
    return X[n_val:], y[n_val:], X[:n_val], y[:n_val]


def standardize(X_train, X_val):
    """
    特征标准化：把每列特征变成均值 0、标准差 1。
    【核心铁律】只能用训练集 X_train 算均值和标准差，再套用到验证集 X_val 上！
    如果把验证集也混进来算均值，就叫“数据泄露”（考试前偷看考题）。
    """
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True) + 1e-8
    return (X_train - mean) / std, (X_val - mean) / std
