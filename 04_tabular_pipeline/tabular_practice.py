r"""
【动手小练习】造 2 列新业务特征 + 调用防泄露流水线 (tabular_practice.py)

运行方式：
    D:\机器学习\.venv\Scripts\python.exe D:\机器学习\04_tabular_pipeline\tabular_practice.py
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "solutions"))
from make_dirty_churn import generate_dirty_csv
from tabular_pipeline_ref import load_raw_csv, TabularPipeline, compute_auc


# 练习 1：动手给数字表格加 2 列新业务特征
def my_feature_engineering(X_num):
    """
    X_num 共有 5 列：
      X_num[:, 0] -> 年龄
      X_num[:, 1] -> 月费
      X_num[:, 2] -> 入网月数
      X_num[:, 3] -> 投诉电话次数
      X_num[:, 4] -> 每月流量 GB
    """
    # TODO 1:
    # 1) 算出月均投诉频率：calls_per_month = X_num[:, 3] / (X_num[:, 2] + 1e-6)
    # 2) 算出每 GB 单价：  fee_per_gb      = X_num[:, 1] / (X_num[:, 4] + 1e-6)
    # 3) 用 np.column_stack([X_num, calls_per_month, fee_per_gb]) 拼成 7 列返回
    raise NotImplementedError("请完成 TODO 1: my_feature_engineering")


# 练习 2：训练并调用完整流水线
def my_train_and_eval(X_num_train, X_cat_train, y_train, X_num_test, X_cat_test):
    pipe = TabularPipeline()
    # TODO 2:
    # 1) 训练流水线：pipe.fit(X_num_train, X_cat_train, y_train)
    # 2) 预测退订概率并返回：return pipe.predict_proba(X_num_test, X_cat_test)
    raise NotImplementedError("请完成 TODO 2: my_train_and_eval")


if __name__ == "__main__":
    csv_path = Path(__file__).resolve().parent / "dirty_churn.csv"
    if not csv_path.exists():
        generate_dirty_csv(csv_path)

    X_num_raw, X_cat, y = load_raw_csv(csv_path)

    try:
        X_num_new = my_feature_engineering(X_num_raw)
        assert X_num_new.shape == (len(y), 7), f"拼接后应该是 7 列，当前形状是 {X_num_new.shape}"
        print("[通过] 练习 1：成功造出 2 列新业务特征，数字表格从 5 列扩充为 7 列！")

        probs = my_train_and_eval(
            X_num_new[:1200], X_cat[:1200], y[:1200],
            X_num_new[1200:], X_cat[1200:]
        )
        acc = float(np.mean((probs >= 0.5).astype(int) == y[1200:]))
        auc = compute_auc(y[1200:], probs)
        print(f"[通过] 练习 2：测试集准确率 = {acc:.2%} | AUC = {auc:.4f}")
    except NotImplementedError as e:
        print(f"[待填] {e}（想先看完整运行结果，请运行 solutions/tabular_pipeline_ref.py）")
