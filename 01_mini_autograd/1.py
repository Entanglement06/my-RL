import math


class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None  # 修正1：必须带下划线，否则会覆盖后面的 backward() 方法
        self._prev = set(_children)    # 修正1：统一带下划线 _prev
        self._op = _op                 # 修正1：统一带下划线 _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward      # 修正2：退回一层缩进，写在 _backward() 外面
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # 修正3：乘的是对面当前的数值(.data)，不是梯度(.grad)
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward      # 修正1 & 2：带下划线且写在外面
        return out

    def __pow__(self, exponent):
        assert isinstance(exponent, (int, float)), "当前仅支持 int/float 常数幂"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward():
            # 修正3：这里同样是用 self.data，不是 self.grad
            self.grad += exponent * (self.data ** (exponent - 1)) * out.grad

        out._backward = _backward      # 修正2：写在外面
        return out

    def tanh(self):
        x = self.data
        # 修正4：+ 1 要写在 math.exp(2 * x) 括号外面
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t ** 2) * out.grad

        out._backward = _backward      # 修正2：写在外面
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "ReLU")

        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    # -------------------- 以下是帮你补全的部分 --------------------

    def backward(self):
        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    # 派生运算（全部复用上面写好的 +、*、**）
    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)


# -------------------- 运行本文件时的简单自测 --------------------
if __name__ == "__main__":
    a = Value(2.0)
    b = Value(3.0)
    c = (a * b + a) * 10  # c = (2*3 + 2) * 10 = 80
    c.backward()
    print("c =", c)
    print("a =", a, "  # 期望 grad = (3 + 1) * 10 = 40.0")
    print("b =", b, "  # 期望 grad = 2 * 10 = 20.0")
