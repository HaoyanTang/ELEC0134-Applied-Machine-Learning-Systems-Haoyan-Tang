import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker
import os

kernel_list = ["linear", "poly", "rbf", "sigmoid"]

def aug_visual(csvname, imgname):
    data = pd.read_csv(os.path.join(r"Model_A\experiments\results_svm",csvname))

    vmin = 0.65
    vmax = 0.95

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes = axes.ravel()

    for ax, kernel in zip(axes, kernel_list):
        df = data[data["kernel"] == kernel].copy()
        df = df.pivot(index = "gamma", columns = "C", values = "test_f1_mean")
        df = df.sort_index(axis=0).sort_index(axis=1)
        Z = df.values
        gamma_vals = df.index.values
        C_vals = df.columns.values

        im = ax.imshow(Z, origin="lower", aspect="auto", cmap="Greys", vmin=vmin, vmax=vmax)

        ax.set_xticks(np.arange(len(C_vals)))
        ax.set_xticklabels([f"{c:.1e}" for c in C_vals], rotation=45, ha="right")
        ax.set_xlabel("C")

        ax.set_yticks(np.arange(len(gamma_vals)))
        ax.set_yticklabels([f"{g:.1e}" for g in gamma_vals])
        ax.set_ylabel("gamma")

        ax.set_title(f"{kernel} kernel — F1")

        for i in range(Z.shape[0]):
            for j in range(Z.shape[1]):
                value = Z[i, j]

                ax.text(
                    j, i,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9
                )

    fig.subplots_adjust(left=0.07, right=0.88, bottom=0.08, top=0.92, wspace=0.30, hspace=0.35)
    fig.suptitle("F1 visulization", y=0.98, fontsize=14)
    cax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("F1")
    plt.savefig(os.path.join(r"Model_A\experiments\results_svm",imgname))