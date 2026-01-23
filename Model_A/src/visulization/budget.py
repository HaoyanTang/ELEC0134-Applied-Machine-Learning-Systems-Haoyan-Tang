import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os

def budget_plot():
    dir = Path("Model_A/experiments/results_svm")
    kernel = "rbf"
    target_gamma = 6e-2
    target_C = 2.2

    budgets = []
    f1_means, f1_stds = [], []
    acc_means, acc_stds = [], []
    prec_means, prec_stds = [], []
    rec_means, rec_stds = [], []


    for csv in dir.glob("augHOG*.csv"):
        budget = int("".join(filter(str.isdigit, csv.stem)))
        df = pd.read_csv(csv)
        mask = df[df["kernel"] == kernel]
        mask = mask.assign(dist=(mask["gamma"] - target_gamma).abs() + (mask["C"] - target_C).abs())
        row = mask.sort_values("dist").iloc[0]

        budgets.append(budget)
        f1_means.append(row["test_f1_mean"])
        f1_stds.append(row["test_f1_std"])
        acc_means.append(row["test_acc_mean"])
        acc_stds.append(row["test_acc_std"])
        prec_means.append(row["test_precision_mean"])
        prec_stds.append(row["test_precision_std"])
        rec_means.append(row["test_recall_mean"])
        rec_stds.append(row["test_recall_std"])

    budgets = np.array(budgets)
    f1_means, f1_stds = np.array(f1_means), np.array(f1_stds)
    acc_means, acc_stds = np.array(acc_means), np.array(acc_stds)
    prec_means, prec_stds = np.array(prec_means), np.array(prec_stds)
    rec_means, rec_stds = np.array(rec_means), np.array(rec_stds)

    idx = np.argsort(budgets)
    budgets = budgets[idx]
    f1_means, f1_stds = f1_means[idx], f1_stds[idx]
    acc_means, acc_stds = acc_means[idx], acc_stds[idx]
    prec_means, prec_stds = prec_means[idx], prec_stds[idx]
    rec_means, rec_stds = rec_means[idx], rec_stds[idx]

    plt.figure(figsize=(8, 5))
    plt.errorbar(budgets, acc_means, yerr=acc_stds,
                marker="o", capsize=4, label="Accuracy")

    plt.errorbar(budgets, prec_means, yerr=prec_stds,
                marker="s", capsize=4, label="Precision")

    plt.errorbar(budgets, rec_means, yerr=rec_stds,
                marker="^", capsize=4, label="Recall")

    plt.errorbar(budgets, f1_means, yerr=f1_stds,
                marker="D", capsize=4, label="F1-score")

    plt.xlabel("Budget (%)")
    plt.ylabel("Metric")
    plt.title("Metric vs Budget")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(r"Model_A\experiments\results_svm", "budget_metric_curve.png"))
