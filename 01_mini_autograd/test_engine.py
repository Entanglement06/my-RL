r"""
自动验收测试脚本（含数值梯度检验）

用法：
  测试你自己写的代码：  ..\.venv\Scripts\python.exe test_engine.py
  测试标准参考代码：    ..\.venv\Scripts\python.exe test_engine.py --ref
"""

import sys
from pathlib import Path


USE_REF = "--ref" in sys.argv
if USE_REF:
    sys.path.insert(0, str(Path(__file__).parent / "solutions"))
    from engine_ref import Value
    from nn_ref import MLP
    print("=== 当前测试目标：标准参考代码 (solutions/) ===\n")
else:
    from engine import Value
    print("=== 当前测试目标：你自己的代码 (engine.py / nn.py) ===\n")


def numerical_grad(fn, inputs, eps=1e-6):
    """
    用最原始的微积分定义 (f(x + eps) - f(x - eps)) / (2 * eps) 估算梯度。
    如果手写的反向传播跟数值梯度误差 < 1e-6，说明你的求导绝对正确！
    """
    grads = []
    for i in range(len(inputs)):
        x_plus = list(inputs)
        x_minus = list(inputs)
        x_plus[i] += eps
        x_minus[i] -= eps
        g = (fn(x_plus).data - fn(x_minus).data) / (2 * eps)
        grads.append(g)
    return grads


def assert_close(actual, expected, tol=1e-5, msg=""):
    if abs(actual - expected) > tol:
        raise AssertionError(
            f"{msg} 期望 {expected:.6f}，实际得到 {actual:.6f}（误差 {abs(actual - expected):.2e}）"
        )


def test_level_1_add_mul():
    """第 1 关：加法与乘法"""
    a = Value(2.0)
    b = Value(-3.0)
    c = Value(10.0)
    d = a * b + c  # 2 * (-3) + 10 = 4
    assert_close(d.data, 4.0, msg="前向计算错误:")
    d.backward()
    assert_close(a.grad, -3.0, msg="a.grad 错误:")
    assert_close(b.grad, 2.0, msg="b.grad 错误:")
    assert_close(c.grad, 1.0, msg="c.grad 错误:")


def test_level_2_activations_and_pow():
    """第 2 关：幂运算、tanh、relu 及数值梯度检验"""
    def expr(vals):
        x, y = Value(vals[0]), Value(vals[1])
        return ((x * y + x ** 2).tanh() + (y - 1.0).relu())

    vals = [0.5, 2.0]
    x, y = Value(vals[0]), Value(vals[1])
    out = (x * y + x ** 2).tanh() + (y - 1.0).relu()
    out.backward()

    num_gx, num_gy = numerical_grad(expr, vals)
    assert_close(x.grad, num_gx, msg="x 数值梯度检验失败:")
    assert_close(y.grad, num_gy, msg="y 数值梯度检验失败:")


def test_level_3_gradient_accumulation():
    """第 3 关：同一变量被多次使用时，梯度必须累加 (+=)"""
    a = Value(3.0)
    b = a + a  # b = 2a -> db/da = 2
    b.backward()
    assert_close(a.grad, 2.0, msg="同一变量复用时梯度未累加 (+=):")

    x = Value(-2.0)
    y = Value(3.0)
    z = (x * y) + (x + y)  # dz/dx = y + 1 = 4, dz/dy = x + 1 = -1
    z.backward()
    assert_close(x.grad, 4.0, msg="多路径梯度累加 x.grad 错误:")
    assert_close(y.grad, -1.0, msg="多路径梯度累加 y.grad 错误:")


def test_level_4_mlp_convergence():
    """第 4 关：用自己的引擎训练 MLP，验证 XOR 能够收敛"""
    import random

    if not USE_REF:
        from nn import MLP as UserMLP
        mlp_cls = UserMLP
    else:
        mlp_cls = MLP

    random.seed(42)
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [0.0, 1.0, 1.0, 0.0]
    model = mlp_cls(2, [4, 1])

    for _ in range(300):
        ypreds = [model(x) for x in xs]
        loss = sum((ypred - y) ** 2 for ypred, y in zip(ypreds, ys)) / len(ys)
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad

    if loss.data >= 0.02:
        raise AssertionError(f"MLP 训练未收敛，300 轮后 loss 仍为 {loss.data:.4f}（期望 < 0.02）")


def main():
    tests = [
        ("第 1 关：加法与乘法前向/反向传播", test_level_1_add_mul),
        ("第 2 关：幂运算、tanh、ReLU（数值梯度检验）", test_level_2_activations_and_pow),
        ("第 3 关：多路径梯度累加 (+=)", test_level_3_gradient_accumulation),
        ("第 4 关：MLP 在 XOR 问题上收敛", test_level_4_mlp_convergence),
    ]

    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except NotImplementedError as e:
            print(f"[TODO] {name}\n       -> 尚未实现：{e}")
        except Exception as e:
            print(f"[FAIL] {name}\n       -> {e}")

    print(f"\n总进度：{passed} / {len(tests)} 关通过")


if __name__ == "__main__":
    main()
