import numpy as np
import src.data as sd
import src.models as sm
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torch
from tqdm import tqdm
import src.visulization as visual
from src.evaluation.cnn_evaluate import evaluate

def run_test():
    BATCH_SIZE = 32
    lr = 0.001
    num_epochs = 20
    depth = 6
    split = [0.2, 0.2, 0.6]

    dropout = 0.3

    train_x, train_y, info = sd.load.data_load_cnn("train")
    val_x, val_y, _ = sd.load.data_load_cnn("val")
    test_x, test_y, _ = sd.load.data_load_cnn("test")

    train_dataset_aug = sd.transform.data_transform_cnn(train_x, train_y, "train", transform="aug")
    val_dataset_aug = sd.transform.data_transform_cnn(val_x, val_y, "val", transform="standard")
    test_dataset_aug = sd.transform.data_transform_cnn(test_x, test_y, "test", transform="aug")#if test, transform is automatically set to std

    train_dataloader_aug = data.DataLoader(dataset=train_dataset_aug, batch_size=BATCH_SIZE, shuffle=True)
    val_dataloader_aug = data.DataLoader(dataset=val_dataset_aug, batch_size=BATCH_SIZE, shuffle=False)
    test_dataloader_aug = data.DataLoader(dataset=test_dataset_aug, batch_size=BATCH_SIZE, shuffle=False)

    model = sm.cnn.Net(in_channels = info['n_channels'], depth = depth, splits = split, dropout = dropout)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    train_loss = []
    val_loss = []
    count = 0
    best_val_loss = float("inf")
    best_epoch = -1
    for epoch in range(num_epochs):
        if count <= 3:
            total_train_loss = 0
            model.train()
            for inputs, targets in tqdm(train_dataloader_aug):
                optimizer.zero_grad()
                outputs = model(inputs)
                targets = targets.squeeze().long()
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                total_train_loss += loss.item()
            avg_train_loss = total_train_loss / len(train_dataloader_aug)
            train_loss.append(avg_train_loss)

            model.eval()
            total_val_loss = 0
            for X, y in val_dataloader_aug:
                outputs = model(X)
                loss = criterion(outputs, y)
                total_val_loss += loss.item()
            avg_val_loss = total_val_loss / len(val_dataloader_aug)
            val_loss.append(avg_val_loss)
            target_values = evaluate(model, val_dataloader_aug)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch = epoch
                torch.save(model.state_dict(), r"Model_B\experiments\results_cnn\best_cnn_model.pth")
            if len(val_loss) >= 2 and val_loss[-1] > val_loss[-2]:
                count += 1
            else:
                count = 0
        else: break

    model.load_state_dict(torch.load(r"Model_B\experiments\results_cnn\best_cnn_model.pth"))
    test_metrics = evaluate(model, test_dataloader_aug)
    print("=" * 60)
    print("Final Test Evaluation Metrics (CNN)")
    print("-" * 60)
    for k, v in test_metrics.items():
        print(f"{k:<10}: {v:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    run_test()