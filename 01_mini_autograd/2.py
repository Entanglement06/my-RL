import random
from engine import Value


class Module:
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self):
        return []


class Neuron(Module):
    def __init__(self, nin, nonlin=True):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0.0)  # 修正1：必须包成 Value，才能求梯度
        self.nonlin = nonlin

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh() if self.nonlin else act

    def parameters(self):
        return self.w + [self.b]


class Layer(Module):
    def __init__(self, nin, nout, nonlin=True):
        self.neurons = [Neuron(nin, nonlin=nonlin) for _ in range(nout)]

    def __call__(self, x):  # 修正2：原代码少写了一个 l（__cal__）
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        # 修正3：parameters 是方法，调用必须加括号 ()
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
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
        # 修正3：同样必须加括号 ()
        return [p for layer in self.layers for p in layer.parameters()]


if __name__ == "__main__":
    random.seed(42)
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [0.0, 1.0, 1.0, 0.0]

    model = MLP(2, [4, 1])
    for epoch in range(1, 401):
        ypreds = [model(x) for x in xs]
        loss = sum((ypred - y) ** 2 for ypred, y in zip(ypreds, ys)) / len(ys)
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad

        if epoch == 1 or epoch % 100 == 0:
            print(f"第 {epoch:3d} 轮 | Loss = {loss.data:.6f}")

    print("\n预测结果：")
    for x, y in zip(xs, ys):
        print(f"  输入 {x} -> 真实 {y:.1f} | 预测 {model(x).data:.4f}")
