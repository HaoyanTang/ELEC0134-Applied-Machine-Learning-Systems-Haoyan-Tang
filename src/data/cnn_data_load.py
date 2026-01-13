from pathlib import Path
import yaml
import pandas as pd

def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_model_collection():
    records = []
    root = Path(r"ELEC0134-Applied-Machine-Learning-Systems-Haoyan-Tang\experiments\results_cnn")

    for run_dir in root.iterdir():
        if not run_dir.is_dir():
            continue

        tgt = run_dir / "target_values.yaml"
        cfg = run_dir / "config.yaml"

        record = {
            "run_name": run_dir.name
        }
        record.update(load_yaml(cfg))
        record.update(load_yaml(tgt))
        records.append(record)

    df = pd.DataFrame(records)
    df.to_csv("experiments_data_collection", index = False)
    return df