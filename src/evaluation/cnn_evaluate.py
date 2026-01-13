import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

@torch.no_grad()
def evaluate(model, val_dataloader):
    model.eval()

    preds_list = []
    targets_list = []

    for inputs, targets in val_dataloader:
        outputs = model(inputs)
        pred = outputs.argmax(dim=1)
        targets = targets.view(-1).long()

        preds_list.append(pred)
        targets_list.append(targets)

    preds_list = torch.cat(preds_list).numpy()
    targets_list = torch.cat(targets_list).numpy()

    return {
        "acc": accuracy_score(targets_list, preds_list),
        "f1": f1_score(targets_list, preds_list),
        "precision": precision_score(targets_list, preds_list),
        "recall": recall_score(targets_list, preds_list),
    }