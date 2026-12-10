"""
标准参考代码：纯 NumPy 从零实现 决策树 -> 随机森林 -> 极简 GBDT

使用数据集：客户流失预测表格（5 个特征 -> 预测客户是否流失 0/1）
特征列：
  0: age (年龄)
  1: monthly_fee (月费)
  2: months_as_customer (在网月数)
  3: support_calls (打客服电话次数)
  4: annual_contract (是否签了年约，0 或 1)
"""

from pathlib import Path
import numpy as np


FEATURE_NAMES = ["年龄(age)", "月费(fee)", "在网月数(months)", "客服电话数(calls)", "是否年约(contract)"]


def load_churn_data():
    """优先读取工作区已有的客户流失表格；若不存在则自动生成一份结构相同的数据。"""
    data_dir = Path(__file__).resolve().parents[2] / "Neural Network Studying" / "data" / "churn"
    train_csv = data_dir / "train.csv"
    val_csv = data_dir / "validation.csv"

    if train_csv.exists() and val_csv.exists():
        # skiprows=1 跳过第一行英文表头，delimiter="," 按逗号拆分 Excel/CSV 表格
        train_raw = np.loadtxt(train_csv, delimiter=",", skiprows=1)
        val_raw = np.loadtxt(val_csv, delimiter=",", skiprows=1)
        # 前 5 列 (:, :5) 是输入特征 X，最后 1 列 (:, 5) 是标签 y (一维数组，长度为样本数 N)
        return train_raw[:, :5], train_raw[:, 5], val_raw[:, :5], val_raw[:, 5]

    # 兜底生成数据
    rng = np.random.default_rng(42)
    N = 1000
    age = rng.integers(18, 70, size=N).astype(float)
    fee = rng.uniform(30, 150, size=N)
    months = rng.integers(1, 72, size=N).astype(float)
    calls = rng.poisson(2.0, size=N).astype(float)
    contract = rng.integers(0, 2, size=N).astype(float)
    X = np.column_stack([age, fee, months, calls, contract])
    logit = -2.2 + 0.015 * fee - 0.03 * months + 0.55 * calls - 1.2 * contract
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(0, 1, size=N) < prob).astype(float)
    return X[:750], y[:750], X[750:], y[750:]


# =====================================================================
# 第一部分：单棵分类决策树 (CART Decision Tree)
# =====================================================================

def gini_impurity(y):
    """
    计算一拨人的基尼不纯度：Gini = 1 - p0^2 - p1^2
    y 是一串 0 和 1，比如 [0, 0, 1, 0] -> p1 = 0.25, p0 = 0.75 -> Gini = 1 - 0.75^2 - 0.25^2 = 0.375
    """
    if len(y) == 0:
        return 0.0
    p1 = np.mean(y == 1.0)  # 1 占的比例（因为 y 里只有 0 和 1，其实直接 np.mean(y) 也一样）
    p0 = 1.0 - p1           # 0 占的比例
    return 1.0 - (p0 ** 2) - (p1 ** 2)


class TreeNode:
    """树上的一个节点：要么是‘继续往下问问题的分叉口’，要么是‘直接给答案的叶子’。"""

    def __init__(self, feature_idx=None, threshold=None, left=None, right=None, value=None):
        self.feature_idx = feature_idx  # 按哪一列特征切分（比如第 3 列：客服电话数）
        self.threshold = threshold      # 分界值是多少（比如 <= 2.0）
        self.left = left                # 满足 <= 分界值 的人走左子树
        self.right = right              # 不满足 (> 分界值) 的人走右子树
        self.value = value              # 如果是叶子节点，这里存最终预测的概率（0~1）


class DecisionTreeClassifier:
    def __init__(self, max_depth=3, min_samples_split=10, max_features=None, rng=None):
        self.max_depth = max_depth                  # 最多往下切几层（防止切太深死记硬背）
        self.min_samples_split = min_samples_split  # 人数少于多少就不再切了
        self.max_features = max_features            # 每次切分只随机看几列（给随机森林用的，单棵树默认全看）
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.root = None

    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        n_samples, n_features = X.shape
        # 停止切分的条件：已经到底了、人数太少了、或者这拨人已经全是一样的标签了
        if depth >= self.max_depth or n_samples < self.min_samples_split or gini_impurity(y) == 0.0:
            # 叶子节点存这拨人里 1 的平均比例（比如 10 个人里 8 个流失，就存 0.8）
            return TreeNode(value=float(np.mean(y)))

        # 决定这次切分要考察哪几列特征
        if self.max_features is None or self.max_features >= n_features:
            feat_indices = range(n_features)
        else:
            # 随机挑 max_features 列（不重复）
            feat_indices = self.rng.choice(n_features, size=self.max_features, replace=False)

        best_gini = 999.0
        best_feat = None
        best_thr = None

        # 穷举每一列、每一个候选分界值，找切完最干净（加权 Gini 最小）的那一刀
        for feat_idx in feat_indices:
            col_values = X[:, feat_idx]
            # 为了速度，连续数值取 15 个分位点当候选切分点（若不同值本来就少于 15 个就直接用 unique）
            unique_vals = np.unique(col_values)
            if len(unique_vals) > 15:
                thresholds = np.quantile(col_values, np.linspace(0.05, 0.95, 15))
                thresholds = np.unique(thresholds)
            else:
                thresholds = unique_vals

            for thr in thresholds:
                left_mask = col_values <= thr   # True 的人去左边，False 的人去右边
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue

                # 左右两拨人的加权平均不纯度（人多的一边权重更大）
                weighted_gini = (
                    (n_left / n_samples) * gini_impurity(y[left_mask])
                    + (n_right / n_samples) * gini_impurity(y[~left_mask])
                )
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feat = feat_idx
                    best_thr = float(thr)

        # 如果找不到任何有效切分，就停下当叶子节点
        if best_feat is None:
            return TreeNode(value=float(np.mean(y)))

        # 按刚刚找到的最好一刀，把人真正分成左右两拨，各自继续往下长子树
        left_mask = X[:, best_feat] <= best_thr
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)
        return TreeNode(feature_idx=best_feat, threshold=best_thr, left=left_child, right=right_child)

    def _predict_one_prob(self, x, node):
        """给单个客户算流失概率：顺着树上的问题一路往下走，直到走到叶子。"""
        if node.value is not None:
            return node.value
        if x[node.feature_idx] <= node.threshold:
            return self._predict_one_prob(x, node.left)
        return self._predict_one_prob(x, node.right)

    def predict_proba(self, X):
        return np.array([self._predict_one_prob(x, self.root) for x in X])

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(float)


def print_tree_rules(node, indent=""):
    """把电脑学出来的树直接打印成人类能读懂的 if-else 规则。"""
    if node.value is not None:
        verdict = "易流失(1)" if node.value >= 0.5 else "留存(0)"
        print(f"{indent}-> 结论：{verdict}（流失概率 {node.value:.1%}）")
        return
    name = FEATURE_NAMES[node.feature_idx]
    print(f"{indent}如果 {name} <= {node.threshold:.2f}:")
    print_tree_rules(node.left, indent + "    ")
    print(f"{indent}否则 ({name} > {node.threshold:.2f}):")
    print_tree_rules(node.right, indent + "    ")


# =====================================================================
# 第二部分：随机森林 (Random Forest = 多棵随机树一起投票)
# =====================================================================

class RandomForestClassifier:
    def __init__(self, n_trees=25, max_depth=6, max_features=3, seed=42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.rng = np.random.default_rng(seed)
        self.trees = []

    def fit(self, X, y):
        self.trees = []
        n_samples = len(X)
        for _ in range(self.n_trees):
            # 有放回随机抽样：抽 n_samples 个行号（允许重复抽到同一个人，这样每棵树看到的数据略有不同）
            sample_indices = self.rng.choice(n_samples, size=n_samples, replace=True)
            X_boot = X[sample_indices]
            y_boot = y[sample_indices]

            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                max_features=self.max_features,
                rng=self.rng,
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def predict(self, X):
        # 收集每棵树预测的概率，形状是 (树的数量, 样本数)，然后按列求所有树的平均概率
        all_probs = np.array([tree.predict_proba(X) for tree in self.trees])
        avg_prob = np.mean(all_probs, axis=0)
        return (avg_prob >= 0.5).astype(float)


# =====================================================================
# 第三部分：极简 GBDT（错题本接力：每棵小回归树专门拟合上一轮剩下的误差）
# =====================================================================

class RegressionStumpTree:
    """
    用于 GBDT 的小型回归树：跟上面的分类树几乎一样，
    区别只在于它预测的是连续小数（比如‘还差 +0.35 没猜准’），所以用方差（MSE）代替基尼不纯度找切分点。
    """

    def __init__(self, max_depth=3, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X, residuals):
        self.root = self._build(X, residuals, depth=0)

    def _build(self, X, r, depth):
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples < self.min_samples_split:
            return TreeNode(value=float(np.mean(r)))

        best_mse = 1e18
        best_feat, best_thr = None, None

        for feat_idx in range(n_features):
            col = X[:, feat_idx]
            unique_vals = np.unique(col)
            thresholds = np.unique(np.quantile(col, np.linspace(0.1, 0.9, 12))) if len(unique_vals) > 12 else unique_vals

            for thr in thresholds:
                left_mask = col <= thr
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left == 0 or n_right == 0:
                    continue
                # 方差（np.var）：衡量一拨数字有多分散，越小说明这拨人的残差越接近同一个数
                mse = (n_left * np.var(r[left_mask]) + n_right * np.var(r[~left_mask])) / n_samples
                if mse < best_mse:
                    best_mse = mse
                    best_feat = feat_idx
                    best_thr = float(thr)

        if best_feat is None:
            return TreeNode(value=float(np.mean(r)))

        mask = X[:, best_feat] <= best_thr
        return TreeNode(
            feature_idx=best_feat,
            threshold=best_thr,
            left=self._build(X[mask], r[mask], depth + 1),
            right=self._build(X[~mask], r[~mask], depth + 1),
        )

    def _pred_one(self, x, node):
        if node.value is not None:
            return node.value
        return self._pred_one(x, node.left if x[node.feature_idx] <= node.threshold else node.right)

    def predict(self, X):
        return np.array([self._pred_one(x, self.root) for x in X])


class SimpleGBDTClassifier:
    """
    极简 GBDT：
    1. 先拿所有人的平均流失率当初始底分
    2. 每一轮算残差 = 真实标签 y - 当前预测值
    3. 种一棵 3 层小树专门去预测这个残差，乘上学习率 lr 累加到总预测里
    """

    def __init__(self, n_trees=40, max_depth=3, lr=0.15):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = lr
        self.base_pred = 0.0
        self.trees = []

    def fit(self, X, y):
        self.base_pred = float(np.mean(y))
        current_pred = np.full(len(y), self.base_pred)  # 生成长度 N、全填 base_pred 的初始预测数组
        self.trees = []

        for _ in range(self.n_trees):
            # 核心就这两行：算还差多少（残差），让下一棵树去补这个差距！
            residuals = y - current_pred
            tree = RegressionStumpTree(max_depth=self.max_depth)
            tree.fit(X, residuals)

            current_pred += self.lr * tree.predict(X)
            self.trees.append(tree)

    def predict(self, X):
        pred = np.full(len(X), self.base_pred)
        for tree in self.trees:
            pred += self.lr * tree.predict(X)
        return (pred >= 0.5).astype(float)


def accuracy(y_pred, y_true):
    return float(np.mean(y_pred == y_true))


def main():
    X_train, y_train, X_val, y_val = load_churn_data()
    print(f"加载客户流失表格成功：训练集 {len(X_train)} 人，验证集 {len(X_val)} 人，共 {X_train.shape[1]} 列特征\n")

    # 1. 浅层单棵决策树（2 层，看它自己总结的业务规则）
    shallow_tree = DecisionTreeClassifier(max_depth=2)
    shallow_tree.fit(X_train, y_train)
    print("=== 1. 看看 2 层决策树自己从表格里总结出的 if-else 规则 ===")
    print_tree_rules(shallow_tree.root)
    print(
        f"-> 浅层单棵树 (depth=2)   | 训练集准确率: {accuracy(shallow_tree.predict(X_train), y_train):.1%} "
        f"| 验证集准确率: {accuracy(shallow_tree.predict(X_val), y_val):.1%}\n"
    )

    # 2. 切太深的单棵决策树（观察过拟合！）
    deep_tree = DecisionTreeClassifier(max_depth=14, min_samples_split=2)
    deep_tree.fit(X_train, y_train)
    print("=== 2. 对比 4 种树模型的训练/验证表现 ===")
    print(
        f"单棵深树 (depth=14，死记硬背) | 训练集准确率: {accuracy(deep_tree.predict(X_train), y_train):.1%} "
        f"| 验证集准确率: {accuracy(deep_tree.predict(X_val), y_val):.1%}"
    )

    # 3. 适中深度的单棵树
    mid_tree = DecisionTreeClassifier(max_depth=5)
    mid_tree.fit(X_train, y_train)
    print(
        f"单棵适中树 (depth=5)          | 训练集准确率: {accuracy(mid_tree.predict(X_train), y_train):.1%} "
        f"| 验证集准确率: {accuracy(mid_tree.predict(X_val), y_val):.1%}"
    )

    # 4. 随机森林（25 棵树投票）
    rf = RandomForestClassifier(n_trees=25, max_depth=6, max_features=3, seed=42)
    rf.fit(X_train, y_train)
    print(
        f"随机森林 (25棵树投票)         | 训练集准确率: {accuracy(rf.predict(X_train), y_train):.1%} "
        f"| 验证集准确率: {accuracy(rf.predict(X_val), y_val):.1%}"
    )

    # 5. GBDT（40 棵小树错题接力）
    gbdt = SimpleGBDTClassifier(n_trees=40, max_depth=3, lr=0.15)
    gbdt.fit(X_train, y_train)
    print(
        f"极简 GBDT (40棵小树补残差)    | 训练集准确率: {accuracy(gbdt.predict(X_train), y_train):.1%} "
        f"| 验证集准确率: {accuracy(gbdt.predict(X_val), y_val):.1%}"
    )


if __name__ == "__main__":
    main()
