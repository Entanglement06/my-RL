"""
标准参考代码：用纯手写引擎训练一个神经网络解决经典 XOR（异或）问题

XOR 数据集（4 个样本）：
- 输入 [0, 0] -> 目标 0
- 输入 [0, 1] -> 目标 1
- 输入 [1, 0] -> 目标 1
- 输入 [1, 1] -> 目标 0

为什么选 XOR？
因为它在平面上无法用一条直线分开（线性不可分），
必须依靠“隐藏层 + 非线性激活函数（tanh）”才能学会！
"""

import random
from nn_ref import MLP


def main():
    # 固定随机种子，保证每次运行结果可复现
    random.seed(42)

    # 1. 准备数据
    xs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    ys = [0.0, 1.0, 1.0, 0.0]

    # 2. 定义模型：2 个输入 -> 隐藏层 4 个神经元 -> 1 个输出
    model = MLP(2, [4, 1])
    print(f"模型总参数量：{len(model.parameters())}")

    # 3. 训练超参数
    lr = 0.1
    epochs = 400

    # 4. 核心训练循环（全宇宙深度学习训练的通用 5 步曲）
    for epoch in range(1, epochs + 1):
        # (1) 前向传播：算出每个样本的预测值
        ypreds = [model(x) for x in xs]

        # (2) 计算损失：均方误差 MSE = mean((ypred - y)^2)
        loss = sum((ypred - y) ** 2 for ypred, y in zip(ypreds, ys)) / len(ys)

        # (3) 梯度清零（极其重要！否则梯度会不断累加导致爆炸）
        model.zero_grad()

        # (4) 反向传播：自动算出每个参数对 loss 的梯度
        loss.backward()

        # (5) 梯度下降更新参数：沿着梯度的反方向走一小步
        for p in model.parameters():
            p.data -= lr * p.grad

        if epoch == 1 or epoch % 40 == 0:
            print(f"Epoch {epoch:3d} | Loss = {loss.data:.6f}")

    # 5. 验收预测结果
    print("\n训练完成！模型在 XOR 上的预测结果：")
    for x, y in zip(xs, ys):
        pred = model(x).data
        print(f"  输入 {x} -> 真实值 {y:.1f} | 预测值 {pred:.4f}")


if __name__ == "__main__":
    main()
