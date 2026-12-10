"""
生成一份贴近真实公司业务数据库的“脏”表格 (dirty_churn.csv)

包含 7 列特征 + 1 列标签：
  0. age                : 年龄（数字，故意随机漏掉约 8% 变成空值 NaN）
  1. monthly_fee        : 月费（数字，故意随机漏掉约 6% 变成空值 NaN）
  2. months_as_customer : 已入网月数（数字，1 ~ 72）
  3. support_calls      : 累计打客服投诉电话次数（数字）
  4. total_gb_used      : 每月使用流量 GB（数字）
  5. contract_type      : 合同类型（文字："month" 月付 / "one_year" 年约 / "two_year" 两年约）
  6. payment_method     : 扣费方式（文字："auto_bank" 银行自动扣款 / "credit_card" 信用卡 / "manual_bill" 手动交费）
  7. churned            : 是否流失（"0" 留存 / "1" 流失）
"""

import csv
from pathlib import Path
import numpy as np


def generate_dirty_csv(csv_path=None, n_samples=1500, seed=42):
    if csv_path is None:
        csv_path = Path(__file__).resolve().parent / "dirty_churn.csv"
    csv_path = Path(csv_path)

    rng = np.random.default_rng(seed)

    age = rng.integers(19, 72, size=n_samples).astype(float)
    months = rng.integers(1, 65, size=n_samples).astype(float)
    total_gb = np.round(rng.uniform(3.0, 120.0, size=n_samples), 1)
    monthly_fee = np.round(rng.uniform(29.0, 169.0, size=n_samples), 2)

    # 投诉次数与在网时长有一定关系，但部分短期用户高频投诉
    calls = rng.poisson(lam=0.8 + 0.03 * months, size=n_samples).astype(float)
    angry_mask = rng.uniform(0, 1, size=n_samples) < 0.18
    calls[angry_mask] += rng.integers(2, 6, size=int(np.sum(angry_mask)))

    contracts = rng.choice(["month", "one_year", "two_year"], size=n_samples, p=[0.55, 0.28, 0.17])
    payments = rng.choice(["auto_bank", "credit_card", "manual_bill"], size=n_samples, p=[0.35, 0.30, 0.35])

    # 真实退订规律很大程度上取决于“月均投诉频率”和“每GB流量单价是否太坑”，外加合同约束
    calls_per_month = calls / months
    fee_per_gb = monthly_fee / total_gb

    logit = (
        -3.2
        + 3.6 * np.clip(calls_per_month, 0, 2.5)
        + 0.35 * np.clip(fee_per_gb, 0, 18.0)
        + np.where(contracts == "month", 1.2, np.where(contracts == "one_year", -0.5, -1.3))
        + np.where(payments == "manual_bill", 0.6, -0.25)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.uniform(0, 1, size=n_samples) < prob).astype(int)

    # 故意制造真实世界常见的缺失值（空字符串 ""）
    age_missing = rng.uniform(0, 1, size=n_samples) < 0.08
    fee_missing = rng.uniform(0, 1, size=n_samples) < 0.06

    header = [
        "age",
        "monthly_fee",
        "months_as_customer",
        "support_calls",
        "total_gb_used",
        "contract_type",
        "payment_method",
        "churned",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n_samples):
            writer.writerow([
                "" if age_missing[i] else f"{age[i]:.0f}",
                "" if fee_missing[i] else f"{monthly_fee[i]:.2f}",
                f"{months[i]:.0f}",
                f"{calls[i]:.0f}",
                f"{total_gb[i]:.1f}",
                contracts[i],
                payments[i],
                str(churned[i]),
            ])

    return csv_path


if __name__ == "__main__":
    out = generate_dirty_csv()
    print(f"已生成拟真脏数据表格：{out}")
