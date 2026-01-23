from src.data import cnn_data_load as data
import matplotlib.pyplot as plt
import os

def build_subset(df, depth=None, splits=None, epo=None):
    mask = True
    if depth is not None:
        mask &= (df["depth"] == depth)
    if splits is not None:
        mask &= (df["splits"].apply(tuple) == splits)
    if epo is not None:
        mask &= (df["epo"] == epo)

    subset = df[mask].copy()
    if depth is None:
        sort_col = "depth"
    elif splits is None:
        sort_col = "splits"
    elif epo is None:
        sort_col = "epo"
    subset = subset.sort_values(sort_col)
    return subset, sort_col

def build_title(depth=None, splits=None, epo=None):
    fixed = []

    if depth is not None:
        fixed.append(f"depth={depth}")

    if splits is not None:
        fixed.append(f"split={splits[0]:.2f}/{splits[1]:.2f}/{splits[2]:.2f}")

    if epo is not None:
        fixed.append(f"epo={epo}")

    fixed_str = ", ".join(fixed)
    return fixed_str

def plot_epochs(df, depth=None, splits=None, epo=None):
    subset, x = build_subset(df, depth=depth, splits=splits, epo=epo)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, t in zip(axes, ["st", "aug"]):
        sub_t = subset[subset["transform"] == t]

        x_vals = sub_t[x].round(2).astype(str)
        ax.set_ylim(0.6, 1.1)
        ax.set_xlabel(x)
        ax.set_title(f"transform = {t}")
        ax.plot(x_vals, sub_t["f1"], linewidth = 2.5, label = "f1", marker = "o")
        ax.plot(x_vals, sub_t["acc"], label = "accuracy", marker = "s")
        ax.plot(x_vals, sub_t["precision"], label = "precision", marker = "^")
        ax.plot(x_vals, sub_t["recall"], label = "recall", marker = "D")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = "lower center", ncol = 4, fontsize = 9)
    fig.suptitle(build_title(depth=depth, splits=splits, epo=epo))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(os.path.join(r"Model_B\experiments\results_cnn", "epochs"))