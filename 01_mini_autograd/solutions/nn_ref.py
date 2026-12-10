"""
标准参考代码：用自己的 Value 引擎搭建神经网络 (Neuron -> Layer -> MLP)

你会发现，神经网络的代码其实极其简洁，完全不是什么神秘黑盒：
- 单个神经元 = sum(w_i * x_i) + b，再套一个激活函数（如 tanh）
- 一层网络   = 多个神经元并排站在一起
- 多层网络   = 把多层串起来，上一层的输出就是下一层的输入
"""

import random
from engine_ref import Value


class Module:
    """所有神经网络组件的基类（模仿 PyTorch 的 nn.Module）。"""

    def zero_grad(self):
        """把所有参数的梯度清零，每次反向传播前必须调用！"""
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []


class Neuron(Module):
    """单个神经元：接收 nin 个输入，输出 1 个 Value。"""

    def __init__(self, nin, nonlin=True):
        # 随机初始化权重 w 和偏置 b
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin  # 是否使用非线性激活函数（最后一层回归通常不用）

    def __call__(self, x):
        # 加权求和：w1*x1 + w2*x2 + ... + b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    """一层全连接网络：由 nout 个独立的神经元组成。"""

    def __init__(self, nin, nout, nonlin=True):
        self.neurons = [Neuron(nin, nonlin=nonlin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        # 如果这一层只有 1 个神经元，直接返回标量 Value，方便外部使用
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """
    多层感知机（Multi-Layer Perceptron）。
    例如 MLP(2, [4, 4, 1]) 表示：
    - 输入层：2 个特征
    - 隐藏层 1：4 个神经元（带 tanh）
    - 隐藏层 2：4 个神经元（带 tanh）
    - 输出层：1 个神经元（线性输出）
    """

    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        self.layers = [
            Layer(sizes[i], sizes[i + 1], nonlin=(i != len(nouts) - 1))
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
