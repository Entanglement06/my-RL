# 阶段 1.1：从零手写迷你自动微分引擎（Mini-Autograd）

欢迎来到成为机器学习高手的第一个工程！

这个项目**不依赖 PyTorch 或 TensorFlow**，只用 Python 自带的 `math` 和 `random`，带你从零写出神经网络最核心的发动机——**自动求导（Autograd）与反向传播（Backpropagation）**。

写完这 ~150 行代码后，你之前觉得模糊的 **神经网络、损失函数、`tanh`、梯度、收敛** 会全部连成一条线。

---

## 一、零基础先懂这 4 个概念

1. **前向传播（Forward）**：把输入数字一步步算成预测结果和损失 `loss`。
   比如：`a = 2, b = 3` → `c = a * b = 6` → `d = c + 1 = 7`。
2. **梯度（Gradient / `grad`）**：
   如果最终结果是 `loss`，那 `a.grad` 的含义非常简单：
   > **“把 `a` 稍微调大一点点（比如 +0.0001），`loss` 会跟着变大多少倍？”**
   - 如果 `a.grad > 0`：说明 `a` 越大，`loss` 越大 → 想让 `loss` 变小，就应该**减小 `a`**。
   - 如果 `a.grad < 0`：说明 `a` 越大，`loss` 越小 → 想让 `loss` 变小，就应该**增大 `a`**。
   - 这就是**梯度下降**：`a = a - lr * a.grad`。
3. **链式法则（Chain Rule）**：
   如果 `a` 影响 `c`，`c` 影响 `loss`，那么 $$\frac{\partial \text{loss}}{\partial a} = \frac{\partial \text{loss}}{\partial c} \times \frac{\partial c}{\partial a}$$
   所以只要每个小运算（`+`, `*`, `tanh`, `relu`）都会算自己的局部导数，就能从 `loss` 一路倒推回所有参数！
4. **为什么梯度更新用 `+=` 而不是 `=`？**
   如果同一个变量 `a` 在公式里出现了两次（比如 `b = a + a`），它通过两条路径影响结果，总梯度必须是两条路径的**叠加**，否则后面的会覆盖前面的。

---

## 二、目录结构

```text
01_mini_autograd/
├── README.md              # 本说明书
├── engine.py              # 【你的练习 1】手写 Value 自动求导引擎（带 TODO）
├── nn.py                  # 【你的练习 2】用 Value 搭神经元、层和多层网络（带 TODO）
├── train.py               # 【你的练习 3】训练网络解决经典非线性问题 XOR
├── test_engine.py         # 自动验收测试（含数值梯度检验）
└── solutions/             # 【标准参考代码】卡壳或写完后用来对照
    ├── engine_ref.py
    ├── nn_ref.py
    └── train_ref.py
```

---

## 三、怎么在 VS Code 里开始操作

在 VS Code 中打开终端（快捷键 ``Ctrl + ` ``），进入本目录：

```powershell
cd 01_mini_autograd
```

### 第 1 步：先运行标准参考代码，看看最终效果

```powershell
# 运行参考版的验收测试（全部 4 关应该都是 PASS）
..\.venv\Scripts\python.exe test_engine.py --ref

# 运行参考版的 XOR 神经网络训练，观察 loss 如何从 ~1.0 收敛到接近 0
..\.venv\Scripts\python.exe solutions\train_ref.py
```

### 第 2 步：按关卡顺序，自己动手写代码

不要一口气全写完，按下面顺序**闯关式**完成：

1. **打开 `engine.py`**，按 `TODO 1` → `TODO 5` 顺序补全：
   - `TODO 1`：加法 `__add__`
   - `TODO 2`：乘法 `__mul__`
   - `TODO 3`：幂运算 `__pow__`
   - `TODO 4`：激活函数 `tanh` 和 `relu`
   - `TODO 5`：反向传播 `backward`（拓扑排序）
   - 每写完一个 TODO，就运行测试看看过了哪几关：
     ```powershell
     ..\.venv\Scripts\python.exe test_engine.py
     ```
2. **打开 `nn.py`**，补全 `Neuron`（单个神经元）、`Layer`（一层）、`MLP`（多层神经网络）。
3. **打开 `train.py`**，补全训练循环（前向传播 → 计算损失 → 清零梯度 → 反向传播 → 梯度下降更新参数），运行：
   ```powershell
   ..\.venv\Scripts\python.exe train.py
   ```

---

## 四、做完后必做的 3 个小实验（真正变成高手的关键）

在 `train.py`（或 `solutions/train_ref.py`）跑通后，动手改改看现象：

1. **注释掉 `p.grad = 0.0`（梯度清零）**：看看 loss 会发生什么？（体会为什么 PyTorch 每次都要写 `optimizer.zero_grad()`）
2. **把学习率 `lr` 改成 `0.001` 和 `2.0`**：分别观察收敛变慢和震荡发散。
3. **把隐藏层里的 `tanh` 去掉（变成纯线性网络）**：你会发现无论训练多少轮，XOR 的 loss 都卡在 `0.25` 下不去——这就是为什么神经网络**必须要有非线性激活函数**！
