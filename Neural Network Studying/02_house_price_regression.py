"""场景 2：用神经网络预测房屋售价（回归）。

运行：..\\.venv\\Scripts\\python.exe 02_house_price_regression.py
首次运行会在 data/housing 下自动生成训练、验证、测试集 CSV。
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "housing"
torch.manual_seed(7)
np.random.seed(7)


def make_dataset(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    area = np.random.uniform(35, 220, n_samples)           # 平方米
    rooms = np.random.randint(1, 6, n_samples)
    age = np.random.uniform(0, 35, n_samples)              # 房龄
    distance = np.random.uniform(1, 30, n_samples)         # 离市中心 km
    renovated = np.random.binomial(1, 0.25, n_samples)

    # 非线性关系：面积的价值会逐渐递减，距离和房龄造成折价。
    price = (
        45
        + 1.8 * area
        + 18 * rooms
        - 2.0 * age
        - 3.2 * distance
        + 30 * renovated
        - 0.0035 * area**2
        + np.random.normal(0, 15, n_samples)
    )
    X = np.column_stack([area, rooms, age, distance, renovated]).astype(np.float32)
    return X, price.astype(np.float32).reshape(-1, 1)


def save_csv(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    header = "area_m2,rooms,age_years,distance_to_center_km,renovated,price_10k"
    np.savetxt(path, np.column_stack([X, y]), delimiter=",", header=header, comments="", fmt="%.5f")


def create_csv_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, size in [("train.csv", 1800), ("validation.csv", 400), ("test.csv", 500)]:
        path = DATA_DIR / filename
        if not path.exists():
            X, y = make_dataset(size)
            save_csv(path, X, y)


def load_csv(filename: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(DATA_DIR / filename, delimiter=",", skiprows=1, dtype=np.float32)
    return values[:, :-1], values[:, -1:]


class PriceNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),  # 回归直接输出售价，不使用 sigmoid
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


create_csv_files()
X_train, y_train = load_csv("train.csv")
X_valid, y_valid = load_csv("validation.csv")
X_test, y_test = load_csv("test.csv")

# 输入特征和售价都标准化，令神经网络训练更稳定。
x_mean, x_std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-7
y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0) + 1e-7
X_train, X_valid, X_test = (X_train - x_mean) / x_std, (X_valid - x_mean) / x_std, (X_test - x_mean) / x_std
y_train_scaled = (y_train - y_mean) / y_std
y_mean_t = torch.tensor(y_mean)
y_std_t = torch.tensor(y_std)

X_train_t, y_train_t = torch.tensor(X_train), torch.tensor(y_train_scaled)
X_valid_t, y_valid_t = torch.tensor(X_valid), torch.tensor(y_valid)
X_test_t, y_test_t = torch.tensor(X_test), torch.tensor(y_test)

model = PriceNetwork()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for epoch in range(1, 501):
    model.train()
    prediction_scaled = model(X_train_t)
    loss = loss_fn(prediction_scaled, y_train_t)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        model.eval()
        with torch.no_grad():
            valid_prediction = model(X_valid_t) * y_std_t + y_mean_t
            mae = torch.mean(torch.abs(valid_prediction - y_valid_t)).item()
        print(f"epoch={epoch:3d}  train_mse={loss.item():.4f}  validation_MAE={mae:.2f} 万元")

model.eval()
with torch.no_grad():
    test_prediction = model(X_test_t) * y_std_t + y_mean_t
    test_mae = torch.mean(torch.abs(test_prediction - y_test_t)).item()
print(f"\n测试集平均绝对误差：{test_mae:.2f} 万元")

# 预测一套新房：100 m²、3 室、房龄 8 年、距中心 5 km、已装修。
new_house = np.array([[100, 3, 8, 5, 1]], dtype=np.float32)
new_house = torch.tensor((new_house - x_mean) / x_std)
with torch.no_grad():
    price = (model(new_house) * y_std_t + y_mean_t).item()
print(f"示例房屋的预测售价：{price:.2f} 万元")
