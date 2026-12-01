"""Chạy toàn bộ phần A: phân khúc khách hàng end-to-end.

Trình tự: load -> explore -> preprocess + lưu data/processing -> phân cụm 3 thuật toán
-> đánh giá metric -> lưu model vào save_models/customer -> vẽ biểu đồ + lưu kết quả cụm.

Chạy từ thư mục gốc project:  python scripts/run_customer.py [--data ...] [--scaler standard|minmax]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# Thêm project root vào sys.path để import src.* khi chạy từ thư mục gốc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.data_io import save_processed
from src.common.logger import get_logger
from src.common.model_io import save_model
from src.customer import clustering, evaluate, explore, preprocess, visualize
from src.customer.data_loader import FEATURE_COLS, load_customers

log = get_logger()

FIG_DIR = "reports/figures/customer"
RESULTS_DIR = "reports/results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân khúc khách hàng (phần A)")
    parser.add_argument("--data", default="data/raw/Mall_Customers.csv")
    parser.add_argument("--scaler", default="standard", choices=["standard", "minmax"])
    args = parser.parse_args()

    log.info("[1/7] Load dữ liệu...")
    df = load_customers(args.data)
    log.info(f"      {df.shape[0]} khách hàng, cột: {list(df.columns)}")

    log.info("[2/7] Khám phá dữ liệu (EDA)...")
    summary = explore.summarize(df)
    n_missing = sum(summary["missing"].values())
    log.info(f"      shape={summary['shape']}, missing={n_missing}, số dòng trùng={summary['n_duplicates']}")
    outliers = explore.detect_outliers_iqr(df)
    log.info(outliers.to_string(index=False))
    explore.plot_distributions(df, FIG_DIR)
    explore.plot_scatter_pairs(df, FIG_DIR)
    explore.plot_correlation(df, FIG_DIR)
    log.info(f"      Đã lưu biểu đồ EDA vào {FIG_DIR}/")

    log.info(f"[3/7] Tiền xử lý + scale (method={args.scaler})...")
    processed = preprocess.build_processed(df, method=args.scaler)
    X = processed["X"]
    paths = save_processed(
        "customers_processed",
        arrays={
            "X": X,
            "X_raw": processed["X_raw"],
            "feature_names": processed["feature_names"],
            "customer_id": processed["customer_id"],
        },
        df=processed["df"],
    )
    log.info(f"      X shape={X.shape}; lưu data xử lý: {paths['npz']} và {paths['csv']}")

    log.info("[4/7] Phân cụm: K-means + DBSCAN + Agglomerative qua lưới tham số...")
    results = clustering.run_all(X)
    log.info(f"      tổng {len(results)} cấu hình")

    log.info("[5/7] Tính metric (silhouette, Davies-Bouldin)...")
    table = evaluate.build_results_table(X, results)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    table.to_csv(os.path.join(RESULTS_DIR, "metrics_table.csv"), index=False)
    log.info("      Top 10 cấu hình theo silhouette:")
    log.info(table.head(10).to_string(index=False))
    best = evaluate.select_best(table)
    best_per_algo = evaluate.select_best_per_algo(table)
    log.info(f"      Best overall: {best['algo']} {best['params']} | K={best['n_clusters']} "
          f"| silhouette={best['silhouette']:.4f} | DB={best['davies_bouldin']:.4f}")

    log.info("[6/7] Lưu model vào save_models/customer/...")
    save_model(processed["scaler"], f"save_models/customer/scaler_{args.scaler}.npz")
    for algo, row in best_per_algo.items():
        model = results[int(row["result_index"])]["model"]
        path = save_model(model, f"save_models/customer/{algo}_best.npz")
        log.info(f"      {path}  (K={row['n_clusters']}, silhouette={row['silhouette']:.4f})")

    log.info("[7/7] Trực quan hóa + lưu kết quả cụm...")
    elbow_df = evaluate.elbow_data(results)
    visualize.plot_elbow(elbow_df, f"{FIG_DIR}/elbow.png")
    visualize.plot_silhouette_vs_k(table, f"{FIG_DIR}/silhouette_vs_k.png")

    best_labels = results[int(best["result_index"])]["labels"]
    title = f"Cụm theo {best['algo']} {best['params']} (K={best['n_clusters']})"
    visualize.plot_clusters_2d(processed["df"], best_labels, "annual_income", "spending_score",
                               f"{FIG_DIR}/clusters_income_spending.png", title=title)
    visualize.plot_clusters_3d(processed["df"], best_labels, f"{FIG_DIR}/clusters_3d.png", title=title)

    agg_row = best_per_algo.get("agglomerative")
    if agg_row is not None:
        agg_model = results[int(agg_row["result_index"])]["model"]
        visualize.plot_dendrogram(agg_model.linkage_matrix_, f"{FIG_DIR}/dendrogram.png",
                                  n_clusters=int(agg_row["n_clusters"]))

    out = processed["df"].copy()
    out["cluster"] = best_labels
    out.to_csv(os.path.join(RESULTS_DIR, "customers_with_clusters.csv"), index=False)

    profile = (
        out[out["cluster"] != -1]
        .groupby("cluster")
        .agg(
            n_customers=("customer_id", "count"),
            mean_age=("age", "mean"),
            mean_annual_income=("annual_income", "mean"),
            mean_spending_score=("spending_score", "mean"),
            pct_female=("gender_code", "mean"),
        )
        .round(2)
    )
    log.info("      Profile từng cụm (model tốt nhất):")
    log.info(profile.to_string())
    log.info(f"      Đã lưu {RESULTS_DIR}/customers_with_clusters.csv và {RESULTS_DIR}/metrics_table.csv")
    log.info("Xong phần A.")


if __name__ == "__main__":
    main()
