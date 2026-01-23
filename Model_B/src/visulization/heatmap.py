from src.data import cnn_data_load as data
import pandas as pd
import matplotlib.pyplot as plt
import os

def _splits_to_label(splits):
    splits = tuple(splits)
    return f"{splits[0]:.2f}/{splits[1]:.2f}/{splits[2]:.2f}"

def plot_heatmap_depth_splits(df, epo=None, metric="f1"):
    df2 = df.copy()

    df2["splits_tuple"] = df2["splits"].apply(tuple)
    df2["splits_label"] = df2["splits_tuple"].apply(_splits_to_label)

    transforms = ["st", "aug"]
    vals = []
    for transform in transforms:
        sub = df2[df2["transform"] == transform]
        if len(sub) == 0:
            continue
        vals.append(sub[metric].astype(float))
    if len(vals) > 0:
        allval = pd.concat(vals)
        vmin = float(allval.min())
        vmax = float(allval.max())

    fig, axes = plt.subplots(1, len(transforms), figsize=(6 * len(transforms), 5), sharey=True)
    for ax, transform in zip(axes, transforms):
        sub = df2[df2["transform"] == transform].copy()

        pivot = sub.pivot_table(
            index="splits_label",
            columns="depth",
            values=metric,
        )

        depth_sorted = sorted(pivot.columns.tolist())
        splits_order = (
            sub[["splits_label", "splits_tuple"]]
            .drop_duplicates()
            .sort_values("splits_tuple")["splits_label"]
            .tolist()
        )
        pivot = pivot.reindex(index=splits_order, columns=depth_sorted)

        im = ax.imshow(pivot.values, origin="lower", aspect="auto", vmin=vmin, vmax=vmax, cmap = "Greys")
        ax.set_title(f"transform = {transform}")
        ax.set_xlabel("depth")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(int(c)) if float(c).is_integer() else str(c) for c in pivot.columns])

        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_ylabel("splits (train/val/test)")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if pd.notna(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im)
    cbar.set_label(metric)

    title = f"Heatmap (x=depth, y=splits, z={metric})"
    title += f" | epo={epo}"
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(os.path.join(r"Model_B\experiments\results_cnn",f"Heatmap (x=depth, y=splits, z={metric})"))
    plt.show()