# 神经网络实战练习（PyTorch）

本目录有两个独立的、自动生成数据集的练习。

在 VS Code 终端中进入这个目录后运行：

```powershell
..\.venv\Scripts\python.exe 01_customer_churn_classification.py
..\.venv\Scripts\python.exe 02_house_price_regression.py
```

## 练习 1：客户流失预测

这是二分类问题。模型输出一个 `logit`，`BCEWithLogitsLoss` 在内部完成 sigmoid 和二元交叉熵计算。观察指标是准确率。

数据集在首次运行时生成到 `data/churn/`：训练集 1600 条、验证集 400 条、测试集 500 条。

## 练习 2：房价预测

这是回归问题。模型直接输出连续数值，使用 `MSELoss`。观察指标是 MAE（平均绝对误差，单位：万元）。

数据集在首次运行时生成到 `data/housing/`：训练集 1800 条、验证集 400 条、测试集 500 条。

## 建议的实验

1. 把隐藏层宽度从 `16, 8` 或 `32, 16` 改小、改大，比较结果。
2. 将学习率 `0.01` 改为 `0.001` 或 `0.1`，看训练稳定性。
3. 删除一层 `ReLU`，观察非线性表达能力的变化。
4. 刻意不标准化输入，比较收敛速度。
