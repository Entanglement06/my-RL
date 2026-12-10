"""
【练习 3】用自己写的神经网络解决 XOR 非线性问题 (train.py)

前提：完成 engine.py 和 nn.py。
如果卡壳了，可以对照 solutions/train_ref.py。
"""

import random
from nn import MLP


def main():
    random.seed(42)

    # 1. XOR 数据集
    xs = [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ]
    ys = [0.0, 1.0, 1.0, 0.0]

    # 2. 创建模型：2 输入 -> 4 隐藏神经元 -> 1 输出
    model = MLP(2, [4, 1])

    lr = 0.1
    epochs = 400

    # 3. 补全深度学习训练 5 步曲
    for epoch in range(1, epochs + 1):
        # TODO 1 (前向传播): 对 xs 里的每个样本 x 调用 model(x)，得到预测列表 ypreds
        # TODO 2 (计算损失): 计算均方误差 MSE = sum((ypred - y) ** 2 for ypred, y in zip(ypreds, ys)) / len(ys)
        # TODO 3 (梯度清零): 调用 model.zero_grad()
        # TODO 4 (反向传播): 调用 loss.backward()
        # TODO 5 (参数更新): 遍历 model.parameters()，执行 p.data -= lr * p.grad
        raise NotImplementedError("请完成 train.py 中的 5 步训练循环")

        if epoch == 1 or epoch % 40 == 0:
            print(f"Epoch {epoch:3d} | Loss = {loss.data:.6f}")

    print("\n训练完成！模型在 XOR 上的预测结果：")
    for x, y in zip(xs, ys):
        pred = model(x).data
        print(f"  输入 {x} -> 真实值 {y:.1f} | 预测值 {pred:.4f}")


if __name__ == "__main__":
    main()
