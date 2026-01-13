import numpy as np
import pandas as pd
import src.data as sd
import src.models as sm
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from tqdm import tqdm
import src.visulization as visual
from src.evaluation.cnn_evaluate import evaluate

NUM_EPOCHS = 15
BATCH_SIZE = 32
lr = 0.001
depth = [1, 2, 3, 4, 5, 6]
splits = [
    [0.33, 0.34, 0.33],
    [0.6, 0.3, 0.1],
    [0.1, 0.3, 0.6],
    [0.2, 0.6, 0.2]
]
dropout = [float(x) for x in np.linspace(0, 0.5, 10)]

train_x, train_y, info = sd.load.data_load_cnn("train")
val_x, val_y, _ = sd.load.data_load_cnn("val")
test_x, test_y, _ = sd.load.data_load_cnn("test")

train_dataset_st = sd.transform.data_transform_cnn(train_x, train_y, "train")
val_dataset_st = sd.transform.data_transform_cnn(val_x, val_y, "val")
test_dataset_st = sd.transform.data_transform_cnn(test_x, test_y, "test")

train_dataset_aug = sd.transform.data_transform_cnn(train_x, train_y, "train", transform="aug")
val_dataset_aug = sd.transform.data_transform_cnn(val_x, val_y, "val", transform="aug")
test_dataset_aug = sd.transform.data_transform_cnn(test_x, test_y, "test", transform="aug")

train_dataloader_st = data.DataLoader(dataset=train_dataset_st, batch_size=BATCH_SIZE, shuffle=True)
val_dataloader_st = data.DataLoader(dataset=val_dataset_st, batch_size=BATCH_SIZE, shuffle=False)
test_dataloader_st = data.DataLoader(dataset=test_dataset_st, batch_size=BATCH_SIZE, shuffle=False)

train_dataloader_aug = data.DataLoader(dataset=train_dataset_aug, batch_size=BATCH_SIZE, shuffle=True)
val_dataloader_aug = data.DataLoader(dataset=val_dataset_aug, batch_size=BATCH_SIZE, shuffle=False)
test_dataloader_aug = data.DataLoader(dataset=test_dataset_aug, batch_size=BATCH_SIZE, shuffle=False)

for i in depth:
    for j in splits:
        for k in dropout:
            cfg = {
            "lr" : lr,
            "epo" : NUM_EPOCHS,
            "depth" : i,
            "splits" : j,
            "dropout" : k,
            "transform" : "st"}
            model = sm.cnn.Net(in_channels = info['n_channels'], depth = i, splits = j, dropout = k)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
            train_loss = []
            val_loss = []
            for epoch in range(NUM_EPOCHS):
                total_train_loss = 0
                model.train()
                for inputs, targets in tqdm(train_dataloader_st):
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    targets = targets.squeeze().long()
                    loss = criterion(outputs, targets)
                    loss.backward()
                    optimizer.step()
                    total_train_loss += loss.item()
                avg_train_loss = total_train_loss / len(train_dataloader_st)
                train_loss.append(avg_train_loss)

                model.eval()
                total_val_loss = 0
                for X, y in val_dataloader_st:
                    outputs = model(X)
                    loss = criterion(outputs, y)
                    total_val_loss += loss.item()
                avg_val_loss = total_val_loss / len(val_dataloader_st)
                val_loss.append(avg_val_loss)
                target_values = evaluate(model, val_dataloader_st)
            visual.visual_cnn_param_selection.save_file(train_loss, val_loss, cfg, target_values, model)

for i in depth:
    for j in splits:
        for k in dropout:
            cfg = {
            "lr" : lr,
            "epo" : NUM_EPOCHS,
            "depth" : i,
            "splits" : j,
            "dropout" : k,
            "transform" : "aug"}
            model = sm.cnn.Net(in_channels = info['n_channels'], depth = i, splits = j, dropout = k)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
            train_loss = []
            val_loss = []
            for epoch in range(NUM_EPOCHS):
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

            visual.visual_cnn_param_selection.save_file(train_loss, val_loss, cfg, target_values, model)

