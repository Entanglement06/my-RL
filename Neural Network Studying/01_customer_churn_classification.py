"""场景 1：用神经网络预测客户是否会流失（二分类）。

运行：..\\.venv\\Scripts\\python.exe 01_customer_churn_classification.py
首次运行会在 data/churn 下自动生成训练、验证、测试集 CSV。
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "churn"
torch.manual_seed(42)
np.random.seed(42)


def make_dataset(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """构造接近真实业务含义的客户特征与是否流失的标签。"""
    age = np.random.randint(18, 71, n_samples)
    monthly_fee = np.random.uniform(30, 200, n_samples)
    months_as_customer = np.random.randint(1, 85, n_samples)
    support_calls = np.random.poisson(2.0, n_samples)
    contract_is_annual = np.random.binomial(1, 0.38, n_samples)

    # 这代表一个隐藏的“客户流失规律”，加入少量随机性模拟现实数据。
    score = (
        -1.5
        + 0.045 * (monthly_fee - 100)
        - 0.035 * months_as_customer
        + 0.42 * support_calls
        - 1.3 * contract_is_annual
        + 0.01 * (age - 40)
        + np.random.normal(0, 0.75, n_samples)
    )
    probability = 1 / (1 + np.exp(-score))
    churned = np.random.binomial(1, probability)

    X = np.column_stack(
        [age, monthly_fee, months_as_customer, support_calls, contract_is_annual]
    ).astype(np.float32)
    return X, churned.astype(np.float32).reshape(-1, 1)


def save_csv(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    header = "age,monthly_fee,months_as_customer,support_calls,annual_contract,churned"
    np.savetxt(path, np.column_stack([X, y]), delimiter=",", header=header, comments="", fmt="%.5f")


def create_csv_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, size in [("train.csv", 1600), ("validation.csv", 400), ("test.csv", 500)]:
        path = DATA_DIR / filename
        if not path.exists():
            X, y = make_dataset(size)
            save_csv(path, X, y)


def load_csv(filename: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(DATA_DIR / filename, delimiter=",", skiprows=1, dtype=np.float32)
    return values[:, :-1], values[:, -1:]


class ChurnNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 16),
            nn.ReLU(), 
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),  # 输出 logits；不要在这里写 Sigmoid
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        probability = torch.sigmoid(model(X))
        prediction = (probability >= 0.5).float()
        return (prediction == y).float().mean().item()


create_csv_files()
X_train, y_train = load_csv("train.csv")
X_valid, y_valid = load_csv("validation.csv")
X_test, y_test = load_csv("test.csv")

# 只能使用训练集的均值、标准差，防止测试集信息泄漏。
mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-7
X_train = (X_train - mean) / std
X_valid = (X_valid - mean) / std
X_test = (X_test - mean) / std

X_train_t, y_train_t = torch.tensor(X_train), torch.tensor(y_train)
X_valid_t, y_valid_t = torch.tensor(X_valid), torch.tensor(y_valid)
X_test_t, y_test_t = torch.tensor(X_test), torch.tensor(y_test)

model = ChurnNetwork()
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(1, 501):
    model.train()
    logits = model(X_train_t)
    loss = loss_fn(logits, y_train_t)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        valid_acc = accuracy(model, X_valid_t, y_valid_t)
        print(f"epoch={epoch:3d}  train_loss={loss.item():.4f}  validation_accuracy={valid_acc:.2%}")

test_acc = accuracy(model, X_test_t, y_test_t)
print(f"\n测试集准确率：{test_acc:.2%}")

# 看一个新客户：年龄 30、月费 160、使用 4 个月、咨询 5 次、非年付。
new_customer = np.array([[30, 160, 4, 5, 0]], dtype=np.float32)
new_customer = torch.tensor((new_customer - mean) / std)
with torch.no_grad():
    p = torch.sigmoid(model(new_customer)).item()
print(f"示例客户的预测流失概率：{p:.2%}")
for name, parameter in model.named_parameters():
    print(name, parameter.shape)