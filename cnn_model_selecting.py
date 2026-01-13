from src.data import cnn_data_load as data
import pandas as pd
import matplotlib.pyplot as plt

df = data.load_model_collection()
def build_subset(df, depth=None, splits=None, dropout=None):
    mask = True
    if depth is not None:
        mask &= (df["depth"] == depth)
    if splits is not None:
        mask &= (df["splits"].apply(tuple) == splits)
    if dropout is not None:
        mask &= (df["dropout"] == dropout)

    subset = df[mask].copy()
    if depth is None:
        sort_col = "depth"
    elif splits is None:
        sort_col = "splits"
    elif dropout is None:
        sort_col = "dropout"
    subset = subset.sort_values(sort_col)
    return subset, sort_col

def build_title(depth=None, splits=None, dropout=None):
    fixed = []

    if depth is not None:
        fixed.append(f"depth={depth}")

    if splits is not None:
        fixed.append(f"split={splits[0]:.2f}/{splits[1]:.2f}/{splits[2]:.2f}")

    if dropout is not None:
        fixed.append(f"dropout={dropout}")

    fixed_str = ", ".join(fixed)
    return fixed_str

def plot_subset(df, depth=None, splits=None, dropout=None):
    subset, x = build_subset(df, depth=depth, splits=splits, dropout=dropout)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, t in zip(axes, ["st", "aug"]):
        sub_t = subset[subset["transform"] == t]

        x_vals = sub_t[x].round(2).astype(str)
        bars = ax.bar(x_vals, sub_t["f1"], edgecolor = "black")
        ax.set_ylim(0.80, 0.95)
        ax.set_xlabel(x)
        ax.set_title(f"transform = {t}")

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=9
            )
    axes[0].set_ylabel("f1")
    fig.suptitle(build_title(depth=depth, splits=splits, dropout=dropout))
    plt.tight_layout()
    plt.show()

plot = plot_subset(df, depth=1, splits=(0.33, 0.34, 0.33))
plot = plot_subset(df, depth=2, splits=(0.33, 0.34, 0.33))
plot = plot_subset(df, depth=3, splits=(0.33, 0.34, 0.33))
plot = plot_subset(df, depth=4, splits=(0.33, 0.34, 0.33))
plot = plot_subset(df, depth=5, splits=(0.33, 0.34, 0.33))
plot = plot_subset(df, depth=6, splits=(0.33, 0.34, 0.33))
