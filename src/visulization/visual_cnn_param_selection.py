import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import datetime
import yaml
import torch
from src.models.cnn import Net

def plot(val_loss, train_loss, run_dir):
    epochs = range(1, len(train_loss) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label="Training Loss", marker='o')
    plt.plot(epochs, val_loss, label="Validation Loss", marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path = run_dir / "loss_curve.png"
    plt.savefig(out_path)
    plt.close()

def make_dir(cfg, target_values):
    base = Path("ELEC0134-Applied-Machine-Learning-Systems-Haoyan-Tang/experiments/results_cnn")
    base.mkdir(parents=True, exist_ok=True)

    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    split_str = "_".join([f"{p:.2f}" for p in cfg["splits"]])
    name = (
        f"{ts}"
        f"_d{cfg['depth']}"
        f"_drop{cfg['dropout']}"
        f"_split{split_str}"
        f"_tfm{cfg['transform']}"
        f"_lr{cfg['lr']}"
        f"_epo{cfg['epo']}"
    )

    dir = base / name
    dir.mkdir(parents=True, exist_ok=False)

    with open(dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    with open(dir / "target_values.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(target_values, f, sort_keys=False, allow_unicode=True)
    return dir

def save_file(train_loss, val_loss, cfg, target_values, model):
    dir = make_dir(cfg, target_values)
    plot(val_loss, train_loss, dir)
    torch.save(model.state_dict(), dir / "model.pt")
    print(f"saved to {dir}")