"""
标准参考代码：真实表格数据端到端工程流水线（零额外依赖，直接秒跑）

完整走通真实业务项目的 4 个标准环节：
1. 清洗脏数据：中位数填补漏填的空值 (NaN) + 文字类别转成 0/1 独热开关列 (One-Hot)
2. 特征工程：用业务常识造 2 列新特征（月均投诉率、每GB流量单价）
3. 5 折交叉验证（5-Fold CV）：把数据分 5 份轮流考 5 场取平均，严格对比“加新特征前 vs 加新特征后”的真实提分
   （内部用封闭流水线：每场考试算中位数时只看当场的训练数据，绝不偷看考卷！）
4. 特征重要性排行 + 错题本复盘：看模型最依赖哪几列，并揪出测试集里猜错得最离谱的 5 个客户
"""

import csv
import sys
from pathlib import Path
import numpy as np

# 复用我们在 03_tree_models 里已经吃透的 GBDT 回归小树组件，并把概率输出用 sigmoid 映射到 (0, 1)
ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "03_tree_models" / "solutions"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tree_ref import RegressionStumpTree
from make_dirty_churn import generate_dirty_csv


# =====================================================================
# 1. 读取带空值和文字的原始 CSV 脏表格
# =====================================================================

def load_raw_csv(csv_path):
    num_rows, cat_rows, y_list = [], [], []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 前 5 列是数字：如果表格里漏填（空字符串 ""），就标成 np.nan（代表空值）
            num_vals = [
                float(row[col]) if row[col] != "" else np.nan
                for col in ["age", "monthly_fee", "months_as_customer", "support_calls", "total_gb_used"]
            ]
            # 后 2 列是英文文字类别
            cat_vals = [row["contract_type"], row["payment_method"]]
            num_rows.append(num_vals)
            cat_rows.append(cat_vals)
            y_list.append(int(row["churned"]))

    return np.array(num_rows, dtype=float), np.array(cat_rows, dtype=object), np.array(y_list, dtype=int)


# =====================================================================
# 2. 特征工程：给数字表新增 2 列业务特征
# =====================================================================

def add_engineered_features(X_num):
    """
    原 5 列：0=年龄, 1=月费, 2=入网月数, 3=累计投诉次数, 4=每月流量GB
    新增第 5 列：月均投诉率 = 投诉次数 / 入网月数（刚入网 1 个月就投诉 3 次的人极易退订）
    新增第 6 列：每GB单价   = 月费 / 每月流量GB（月费贵又没怎么用流量的人觉得亏，容易退订）
    """
    calls_per_month = X_num[:, 3] / (X_num[:, 2] + 1e-6)
    fee_per_gb = X_num[:, 1] / (X_num[:, 4] + 1e-6)
    return np.column_stack([X_num, calls_per_month, fee_per_gb])


# =====================================================================
# 3. 防泄露预处理流水线（补空值 + 文字转 0/1 开关 + GBDT 模型）
# =====================================================================

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LogisticGBDT:
    """对数几率版 GBDT：用 35 棵 3 层矮树接力补差价，输出 0~1 的退订概率。"""

    def __init__(self, n_trees=35, max_depth=3, lr=0.08):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = lr
        self.base_logit = 0.0
        self.trees = []

    def fit(self, X, y):
        p = np.clip(np.mean(y), 1e-5, 1.0 - 1e-5)
        self.base_logit = float(np.log(p / (1.0 - p)))
        scores = np.full(len(y), self.base_logit)
        self.trees = []

        for _ in range(self.n_trees):
            probs = sigmoid(scores)
            residuals = y - probs  # 还差多少没猜准
            tree = RegressionStumpTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            # 二阶近似缩放一步到位，收敛更快更准
            scores += self.lr * 4.0 * tree.predict(X)
            self.trees.append(tree)

    def predict_proba(self, X):
        scores = np.full(len(X), self.base_logit)
        for tree in self.trees:
            scores += self.lr * 4.0 * tree.predict(X)
        return sigmoid(scores)


class TabularPipeline:
    """
    把“补空值 -> 文字转 0/1 独热编码 -> GBDT 模型”绑成一条封闭流水线：
    - fit 时：只拿训练数据记住每一列的中位数、每一列有哪些文字取值
    - predict 时：直接拿刚才记住的规则处理考卷，绝不偷看考卷统计量（防数据泄露）
    """

    def __init__(self):
        self.medians = None
        self.categories_per_col = None
        self.model = LogisticGBDT(n_trees=35, max_depth=3, lr=0.08)

    def _transform_features(self, X_num, X_cat):
        # 1) 复制一份数字表，把里面的空值 nan 换成训练时记下的该列中位数
        X_num_clean = X_num.copy()
        for col in range(X_num_clean.shape[1]):
            nan_mask = np.isnan(X_num_clean[:, col])
            X_num_clean[nan_mask, col] = self.medians[col]

        # 2) 把每一列文字拆成多列 0/1 开关（独热编码 One-Hot）
        onehot_cols = []
        for col, known_words in enumerate(self.categories_per_col):
            for word in known_words:
                onehot_cols.append((X_cat[:, col] == word).astype(float))

        return np.column_stack([X_num_clean] + onehot_cols)

    def fit(self, X_num, X_cat, y):
        # np.nanmedian：忽略空值 nan，算出剩下正常数字的中位数
        self.medians = np.nanmedian(X_num, axis=0)
        self.categories_per_col = [np.unique(X_cat[:, c]) for c in range(X_cat.shape[1])]
        X_full = self._transform_features(X_num, X_cat)
        self.model.fit(X_full, y)
        return self

    def predict_proba(self, X_num, X_cat):
        X_full = self._transform_features(X_num, X_cat)
        return self.model.predict_proba(X_full)


# =====================================================================
# 4. 评估指标（准确率 & AUC）与 5 折交叉验证
# =====================================================================

def compute_auc(y_true, y_prob):
    """
    计算 AUC（0.5 ~ 1.0）：
    直观含义：随机挑一个真退订的人(1)和一个留存的人(0)，模型给真退订的人打分更高的概率是多少。
    """
    pos_scores = y_prob[y_true == 1]
    neg_scores = y_prob[y_true == 0]
    # 比较每一对 (正样本分 > 负样本分 记 1 分，相等记 0.5 分)
    diff = pos_scores[:, None] - neg_scores[None, :]
    wins = np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
    return float(wins / (len(pos_scores) * len(neg_scores)))


def evaluate_5fold_cv(X_num, X_cat, y, seed=42):
    """把数据随机打乱平分成 5 份，轮流拿 1 份当考卷、剩下 4 份训练，考 5 场算平均分。"""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    folds = np.array_split(indices, 5)

    accs, aucs = [], []
    for k in range(5):
        val_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(5) if j != k])

        pipe = TabularPipeline()
        pipe.fit(X_num[train_idx], X_cat[train_idx], y[train_idx])
        probs = pipe.predict_proba(X_num[val_idx], X_cat[val_idx])

        accs.append(float(np.mean((probs >= 0.5).astype(int) == y[val_idx])))
        aucs.append(compute_auc(y[val_idx], probs))

    return float(np.mean(accs)), float(np.mean(aucs))


def main():
    csv_path = Path(__file__).resolve().parent.parent / "dirty_churn.csv"
    if not csv_path.exists():
        generate_dirty_csv(csv_path)

    X_num_raw, X_cat, y = load_raw_csv(csv_path)
    print(
        f"读取脏表格完成：共 {len(y)} 名客户（年龄漏填 {int(np.sum(np.isnan(X_num_raw[:, 0])))} 人，"
        f"月费漏填 {int(np.sum(np.isnan(X_num_raw[:, 1])))} 人），整体退订率 {np.mean(y):.1%}\n"
    )

    # 先切出最后 20%（300 人）当终极测试集，前面 80%（1200 人）用来做 5 折交叉验证
    rng = np.random.default_rng(42)
    perm_idx = rng.permutation(len(y))
    train_idx, test_idx = perm_idx[:1200], perm_idx[1200:]

    # 实验 1：只用原始 7 列特征考 5 场
    raw_acc, raw_auc = evaluate_5fold_cv(X_num_raw[train_idx], X_cat[train_idx], y[train_idx])

    # 实验 2：加上 2 列我们自己造的业务特征后再考 5 场
    X_num_eng = add_engineered_features(X_num_raw)
    eng_acc, eng_auc = evaluate_5fold_cv(X_num_eng[train_idx], X_cat[train_idx], y[train_idx])

    print("=== 1. 5 折交叉验证（轮流考 5 场取平均）对比 ===")
    print(f"只用原始特征 (7列)       -> 平均准确率: {raw_acc:.2%} | 平均 AUC: {raw_auc:.4f}")
    print(f"加上业务新特征后 (9列)   -> 平均准确率: {eng_acc:.2%} | 平均 AUC: {eng_auc:.4f}")
    print(f"（模型参数一行没改，仅靠加了 2 列业务比值特征，AUC 直接涨了 +{eng_auc - raw_auc:.4f}）\n")

    # 实验 3：在 1200 人上训练完整流水线，在 300 人终极测试集上测特征重要性
    pipe = TabularPipeline().fit(X_num_eng[train_idx], X_cat[train_idx], y[train_idx])
    base_probs = pipe.predict_proba(X_num_eng[test_idx], X_cat[test_idx])
    base_auc = compute_auc(y[test_idx], base_probs)
    base_acc = float(np.mean((base_probs >= 0.5).astype(int) == y[test_idx]))
    print(f"=== 2. 终极测试集表现 -> 准确率: {base_acc:.2%} | AUC: {base_auc:.4f} ===\n")

    # 排列重要性：故意把某一列在测试集上随机打乱（废掉这一列的信息），看 AUC 掉多少！掉得越多说明这一列越重要！
    col_specs = [
        ("num", 0, "年龄(age)"),
        ("num", 1, "月费(monthly_fee)"),
        ("num", 2, "入网月数(months)"),
        ("num", 3, "投诉总次数(calls)"),
        ("num", 4, "月流量(total_gb)"),
        ("num", 5, "【新造】月均投诉率(calls/month)"),
        ("num", 6, "【新造】每GB单价(fee/gb)"),
        ("cat", 0, "合同类型(contract_type)"),
        ("cat", 1, "扣费方式(payment_method)"),
    ]
    drops = []
    for kind, c_idx, name in col_specs:
        drop_list = []
        for _ in range(5):
            xn_copy = X_num_eng[test_idx].copy()
            xc_copy = X_cat[test_idx].copy()
            if kind == "num":
                rng.shuffle(xn_copy[:, c_idx])
            else:
                rng.shuffle(xc_copy[:, c_idx])
            shuffled_auc = compute_auc(y[test_idx], pipe.predict_proba(xn_copy, xc_copy))
            drop_list.append(base_auc - shuffled_auc)
        drops.append((float(np.mean(drop_list)), name))

    drops.sort(reverse=True)
    print("=== 3. 模型最看重哪几列？（打乱该列后 AUC 掉了多少） ===")
    for rank, (drop, name) in enumerate(drops, start=1):
        print(f"  第 {rank} 名: {name:30s} (失去它 AUC 掉 {drop:+.4f})")

    # 实验 4：错题本复盘（挑出测试集里模型把握超大却猜反了的前 5 个人）
    y_test = y[test_idx]
    worst_5 = np.argsort(np.abs(y_test - base_probs))[::-1][:5]
    print("\n=== 4. 错题本复盘：测试集里模型错得最离谱的 5 个客户 ===")
    for i in worst_5:
        orig_i = test_idx[i]
        rn = X_num_eng[orig_i]
        rc = X_cat[orig_i]
        fee_str = "漏填" if np.isnan(rn[1]) else f"{rn[1]:.0f}"
        print(
            f"  客户#{orig_i:4d} | 真实={y_test[i]} | 模型猜退订概率={base_probs[i]:.1%} | "
            f"月费={fee_str}, 在网={rn[2]:.0f}月, 投诉={rn[3]:.0f}次, 流量={rn[4]:.0f}G, "
            f"合同={rc[0]}, 扣费={rc[1]}"
        )


if __name__ == "__main__":
    main()
