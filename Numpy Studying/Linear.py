import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

X = 2 * np.random.rand(100, 1)
y = 3 * X + 2 + np.random.randn(100, 1) * 0.3

w = np.random.randn(1, 1)
b = 0.0

lr = 0.1
epochs = 1000
losses = []

for _ in range(epochs):
    # 1. 前向传播：预测
    y_pred = X @ w + b

    # 2. 损失：均方误差
    error = y_pred - y
    loss = np.mean(error ** 2)
    losses.append(loss)

    # 3. 梯度
    dw = 2 / len(X) * X.T @ error
    db = 2 / len(X) * np.sum(error)

    # 4. 梯度下降更新
    w -= lr * dw
    b -= lr * db

print("w =", w.item())
print("b =", b)
print("最终损失 =", losses[-1])

plt.plot(losses)
plt.xlabel("epoch")
plt.ylabel("MSE loss")
plt.show()