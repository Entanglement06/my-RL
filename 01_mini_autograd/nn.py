"""
【练习 2】用自己写的 Value 引擎搭建神经网络 (nn.py)

前提：先完成 engine.py 并通过 test_engine.py 的前 3 关。
如果卡壳了，可以对照 solutions/nn_ref.py。
"""

import random
from engine import Value


class Module:
    """所有神经网络组件的基类。"""

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []


class Neuron(Module):
    """单个神经元：接收 nin 个输入，输出 1 个 Value。"""

    def __init__(self, nin, nonlin=True):
        # TODO 1:
        # 初始化权重列表 self.w（长度为 nin，每个元素是 Value(random.uniform(-1, 1))）
        # 初始化偏置 self.b = Value(0.0)
        # 保存 self.nonlin = nonlin
        raise NotImplementedError("请完成 Neuron.__init__")

    def __call__(self, x):
        # TODO 2:
        # 计算加权和：act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        # 如果 self.nonlin 为 True，返回 act.tanh()，否则返回 act
        raise NotImplementedError("请完成 Neuron.__call__")

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    """一层全连接网络：由 nout 个 Neuron 组成。"""

    def __init__(self, nin, nout, nonlin=True):
        # TODO 3: 创建 nout 个 Neuron(nin, nonlin=nonlin) 放到 self.neurons 列表里
        raise NotImplementedError("请完成 Layer.__init__")

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """多层感知机：把多层 Layer 串起来。"""

    def __init__(self, nin, nouts):
        # TODO 4:
        # sizes = [nin] + nouts
        # 依次创建 Layer(sizes[i], sizes[i + 1], nonlin=(i != len(nouts) - 1))
        # 注意：最后一层不加激活函数（nonlin=False）
        raise NotImplementedError("请完成 MLP.__init__")

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
