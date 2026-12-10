"""
标准参考代码：迷你自动微分引擎 (Mini-Autograd)

核心思想：
把普通数字包装成 Value 对象。每次做加、乘、幂、tanh、relu 运算时，
不仅算出结果，还顺便记录：
1. 我是由哪几个 Value 算出来的（_prev）
2. 反向传播时，怎么把我的梯度传回给我的父节点（_backward）
"""

import math


class Value:
    """包装一个标量数值，并支持自动求导（反向传播）。"""

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)       # 当前节点的数值
        self.grad = 0.0               # d(loss) / d(self)，初始为 0
        self._backward = lambda: None # 定义当前节点如何把梯度传给父节点
        self._prev = set(_children)   # 产生当前节点的父节点集合
        self._op = _op                # 产生当前节点的运算符号（方便调试）
        self.label = label            # 可选名字（方便打印）

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # -------------------- 核心基础运算 --------------------

    def __add__(self, other):
        # 允许 Value + 普通数字（如 x + 1.0）
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # out = self + other
            # d(out)/d(self) = 1, d(out)/d(other) = 1
            # 链式法则：父节点梯度 += 1.0 * out.grad
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # out = self * other
            # d(out)/d(self) = other.data
            # d(out)/d(other) = self.data
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, exponent):
        assert isinstance(exponent, (int, float)), "当前仅支持 int/float 常数幂"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward():
            # out = self ** n
            # d(out)/d(self) = n * (self ** (n - 1))
            self.grad += (exponent * (self.data ** (exponent - 1))) * out.grad

        out._backward = _backward
        return out

    # -------------------- 激活函数 --------------------

    def tanh(self):
        """
        双曲正切激活函数：把任意实数压缩到 (-1, 1) 之间。
        导数公式：d(tanh(x))/dx = 1 - tanh(x)^2
        注意：当 |x| 很大时，tanh(x) 接近 ±1，导数接近 0，这就是“梯度消失”的直观来源。
        """
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t ** 2) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        """
        ReLU 激活函数：max(0, x)
        导数：x > 0 时为 1，否则为 0。
        正区间导数恒为 1，所以比 tanh 更不容易发生梯度消失。
        """
        out = Value(self.data if self.data > 0 else 0.0, (self,), "ReLU")

        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # -------------------- 反向传播入口 --------------------

    def backward(self):
        """
        从当前节点（通常是 loss）出发，自动计算计算图中所有节点的梯度。
        必须按“拓扑排序的逆序”执行：先算完下游节点，再传给上游节点。
        """
        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        # loss 对自身的导数恒为 1.0
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    # -------------------- 派生运算（全部复用上面的核心运算） --------------------

    def __neg__(self):          # -self
        return self * -1

    def __radd__(self, other):  # other + self（例如 2 + Value(3)）
        return self + other

    def __sub__(self, other):   # self - other
        return self + (-other)

    def __rsub__(self, other):  # other - self
        return other + (-self)

    def __rmul__(self, other):  # other * self（例如 2 * Value(3)）
        return self * other

    def __truediv__(self, other):   # self / other
        return self * (other ** -1)

    def __rtruediv__(self, other):  # other / self
        return other * (self ** -1)
