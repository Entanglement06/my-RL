r"""
【动手小练习】树模型的 3 个最核心片段 (tree_practice.py)

不需要从零背整棵树框架，只需要亲手填对下面 3 个决定树模型灵魂的小函数（总共不到 10 行代码），
就能验证你是不是真懂了“基尼不纯度”、“随机森林投票”和“GBDT 残差接力”。

直接点右上角运行按钮，或在终端执行：
    D:\机器学习\.venv\Scripts\python.exe D:\机器学习\03_tree_models\tree_practice.py
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))
from tree_ref import load_churn_data, DecisionTreeClassifier, RegressionStumpTree, accuracy


# 练习 1：写基尼不纯度 Gini = 1 - p0^2 - p1^2
def my_gini(y):
    if len(y) == 0:
        return 0.0
    # TODO 1:
    # 算出 y 里面等于 1.0 的比例 p1（用 np.mean(y == 1.0)），以及 p0 = 1.0 - p1
    # 返回 1.0 - p0**2 - p1**2
    raise NotImplementedError("请完成 TODO 1: my_gini")


# 练习 2：写随机森林的“多棵树投票取平均”
def my_forest_predict(trees, X):
    # TODO 2:
    # trees 是一个装了很多棵 DecisionTreeClassifier 的列表
    # 1) 让每棵树调用 tree.predict_proba(X)，装进 np.array(...)，得到形状 (树的数量, 样本数) 的表格
    # 2) 用 np.mean(..., axis=0) 竖着算出每个样本被所有树投票的平均概率
    # 3) 平均概率 >= 0.5 判为 1.0，否则 0.0（用 .astype(float)）并返回
    raise NotImplementedError("请完成 TODO 2: my_forest_predict")


# 练习 3：写 GBDT 的“错题残差接力”训练循环
def my_gbdt_fit(X, y, n_trees=30, lr=0.15):
    base_pred = float(np.mean(y))
    current_pred = np.full(len(y), base_pred)
    trees = []

    for _ in range(n_trees):
        # TODO 3:
        # 1) 算出当前还差多少没猜准：residuals = y - current_pred
        # 2) 创建一棵小树 tree = RegressionStumpTree(max_depth=3)，调用 tree.fit(X, residuals) 让它专门学残差
        # 3) 把这棵小树补上的部分累加进总预测：current_pred += lr * tree.predict(X)
        # 4) trees.append(tree)
        raise NotImplementedError("请完成 TODO 3: my_gbdt_fit")

    return base_pred, trees


def check_step_1():
    g = my_gini(np.array([1.0, 1.0, 0.0, 0.0]))
    assert abs(g - 0.5) < 1e-6, f"五五开数据的 Gini 应该是 0.5，你算出来是 {g}"
    return "基尼不纯度计算正确（Gini = 0.5）"


def check_step_2(X_train, y_train, X_val, y_val):
    rng = np.random.default_rng(42)
    forest = []
    for _ in range(15):
        idx = rng.choice(len(X_train), size=len(X_train), replace=True)
        t = DecisionTreeClassifier(max_depth=6, max_features=3, rng=rng)
        t.fit(X_train[idx], y_train[idx])
        forest.append(t)
    rf_preds = my_forest_predict(forest, X_val)
    return f"随机森林验证集准确率 = {accuracy(rf_preds, y_val):.1%}"


def check_step_3(X_train, y_train, X_val, y_val):
    base, gbdt_trees = my_gbdt_fit(X_train, y_train)
    pred = np.full(len(X_val), base)
    for t in gbdt_trees:
        pred += 0.15 * t.predict(X_val)
    gbdt_preds = (pred >= 0.5).astype(float)
    return f"GBDT 验证集准确率 = {accuracy(gbdt_preds, y_val):.1%}"


if __name__ == "__main__":
    X_train, y_train, X_val, y_val = load_churn_data()
    tasks = [
        ("练习 1：基尼不纯度 (my_gini)", lambda: check_step_1()),
        ("练习 2：随机森林投票 (my_forest_predict)", lambda: check_step_2(X_train, y_train, X_val, y_val)),
        ("练习 3：GBDT 错题接力 (my_gbdt_fit)", lambda: check_step_3(X_train, y_train, X_val, y_val)),
    ]

    passed = 0
    for title, fn in tasks:
        try:
            detail = fn()
            print(f"[通过] {title} -> {detail}")
            passed += 1
        except NotImplementedError as e:
            print(f"[待填] {title} -> 还没写（{e}）")
        except Exception as e:
            print(f"[报错] {title} -> {e}")

    print(f"\n当前进度：{passed} / {len(tasks)} 完成（想先看完整运行效果，请运行 solutions/tree_ref.py）")
