import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# 1. 生成两类训练数据
n_per_class = 100

# 类别 0：大致分布在左下方
X0 = np.random.randn(n_per_class, 2) + np.array([-2, -2])

# 类别 1：大致分布在右上方
X1 = np.random.randn(n_per_class, 2) + np.array([2, 2])

X = np.vstack([X0, X1])  # (200, 2)
y = np.vstack([
    np.zeros((n_per_class, 1)),
    np.ones((n_per_class, 1))
])  # (200, 1)

# 2. sigmoid：把任意实数变成 0~1 的概率
def sigmoid(z):
    z = np.clip(z, -500, 500)  # 防止 exp 溢出
    return 1 / (1 + np.exp(-z))

# 3. 初始化参数
w = np.random.randn(2, 1) * 0.01
b = 0.0

lr = 0.1
epochs = 1000
losses = []

# 4. 训练
for epoch in range(epochs):
    # 前向传播：线性输出 -> 概率
    z = X @ w + b
    y_prob = sigmoid(z)

    # 二元交叉熵损失（BCE）
    epsilon = 1e-8
    loss = -np.mean(
        y * np.log(y_prob + epsilon)
        + (1 - y) * np.log(1 - y_prob + epsilon)
    )
    losses.append(loss)

    # 梯度
    error = y_prob - y
    dw = X.T @ error / len(X)
    db = np.mean(error)

    # 梯度下降更新
    w -= lr * dw
    b -= lr * db

    if epoch % 100 == 0:
        print(f"epoch={epoch:4d}, loss={loss:.4f}")

# 5. 预测与准确率
y_pred = (y_prob >= 0.5).astype(int)
accuracy = np.mean(y_pred == y)

print("\n训练完成")
print("w =", w.ravel())
print("b =", b)
print(f"accuracy = {accuracy:.2%}")

# 6. 画损失曲线
plt.figure(figsize=(6, 4))
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Binary Cross Entropy Loss")
plt.title("Training Loss")
plt.show()

# 7. 画数据点和分类边界
plt.figure(figsize=(6, 5))
plt.scatter(X[y.ravel() == 0, 0], X[y.ravel() == 0, 1], label="class 0")
plt.scatter(X[y.ravel() == 1, 0], X[y.ravel() == 1, 1], label="class 1")

x_values = np.array([X[:, 0].min() - 1, X[:, 0].max() + 1])
y_values = -(w[0, 0] * x_values + b) / w[1, 0]
plt.plot(x_values, y_values, "k--", label="decision boundary")

plt.xlabel("feature 1")
plt.ylabel("feature 2")
plt.legend()
plt.title("Logistic Regression Decision Boundary")
plt.show()