import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 固定随机结果，方便复现
torch.manual_seed(42)

# 1. 生成二维数据
n_samples = 1000
X = torch.randn(n_samples, 2)

# 点到原点的距离平方：圆内为 1，圆外为 0
distance_squared = X[:, 0] ** 2 + X[:, 1] ** 2
y = (distance_squared < 1.5).float().reshape(-1, 1)

# 2. 定义神经网络
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 16),  # 输入 2 个特征，输出 16 个神经元
            nn.ReLU(),         # 激活函数
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)    # 输出 1 个数：属于类别 1 的“原始分数”
        )

    def forward(self, x):
        return self.network(x)

model = NeuralNetwork()

# 3. 损失函数与优化器
# BCEWithLogitsLoss = sigmoid + 二元交叉熵，数值上更稳定
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 4. 训练循环
epochs = 1000
losses = []

for epoch in range(epochs):
    # 前向传播
    logits = model(X)
    loss = loss_fn(logits, y)

    # 反向传播与参数更新
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

    if epoch % 100 == 0:
        print(f"epoch={epoch:4d}, loss={loss.item():.4f}")

# 5. 计算准确率
with torch.no_grad():
    logits = model(X)
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()
    accuracy = (predictions == y).float().mean()

print(f"\n训练准确率：{accuracy.item():.2%}")

# 6. 绘制损失曲线
plt.figure(figsize=(6, 4))
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()

# 7. 绘制真实数据分类情况
plt.figure(figsize=(6, 5))
plt.scatter(
    X[:, 0].numpy(),
    X[:, 1].numpy(),
    c=y[:, 0].numpy(),
    cmap="coolwarm",
    s=12
)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Training Data: Inside Circle = Class 1")
plt.colorbar(label="Class")
plt.show()