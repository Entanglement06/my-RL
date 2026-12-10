"""
一键视觉对比实验：欠拟合 vs 刚好学会 vs 过拟合

运行后会在上级目录生成 compare_3_cases.png，
你可以用眼睛直接看到：
1. 欠拟合（太简单）：只能画一条直线，训练集和验证集准确率都低
2. 刚好学会（适中 + L2 正则）：平滑曲线，训练集和验证集都高
3. 过拟合（太复杂 + 无正则）：边界扭曲去硬套噪点，验证集 Loss 后期明显抬头变差！
"""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_utils import make_moons, train_val_split, standardize
from mlp_numpy_ref import train_model, plot_decision_boundary


def main():
    # 故意用较少样本 + 较大噪声，让过拟合现象非常明显
    X, y = make_moons(n_samples=120, noise=0.33, seed=12)
    X_train, y_train, X_val, y_val = train_val_split(X, y, val_ratio=0.35)
    X_train, X_val = standardize(X_train, X_val)

    configs = [
        ("1. Underfitting (hidden=1)", dict(hidden_dim=1, lr=0.3, reg_lambda=0.0, epochs=600)),
        ("2. Good Fit (hidden=16, L2=0.003)", dict(hidden_dim=16, lr=0.3, reg_lambda=0.003, epochs=1200)),
        ("3. Overfitting (hidden=64, no L2)", dict(hidden_dim=64, lr=0.8, reg_lambda=0.0, epochs=6000)),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    for col, (name, cfg) in enumerate(configs):
        model, history = train_model(X_train, y_train, X_val, y_val, **cfg)
        tr_acc = model.accuracy(X_train, y_train)
        va_acc = model.accuracy(X_val, y_val)
        print(f"{name:36s} -> Train Acc: {tr_acc:.1%} | Val Acc: {va_acc:.1%} | Final Val Loss: {history['val_loss'][-1]:.4f}")

        # 上排：决策边界
        plot_decision_boundary(
            axes[0, col], model, X_train, y_train, X_val, y_val,
            title=f"{name}\nTrain {tr_acc:.1%} | Val {va_acc:.1%}"
        )

        # 下排：Train vs Val Loss 曲线
        ax_loss = axes[1, col]
        ax_loss.plot(history["train_loss"], label="Train Loss")
        ax_loss.plot(history["val_loss"], label="Val Loss", linestyle="--")
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss")
        ax_loss.set_title("Loss Curve")
        ax_loss.legend()
        ax_loss.grid(alpha=0.3)

    out_path = Path(__file__).resolve().parent.parent / "compare_3_cases.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\n三图对比已保存到：{out_path}")


if __name__ == "__main__":
    main()
