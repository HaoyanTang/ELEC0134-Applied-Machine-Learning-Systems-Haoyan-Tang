from torchvision.transforms import v2
import torch
import numpy as np
from torch.utils.data import Dataset
import sklearn
from sklearn import preprocessing
import skimage as ski

class TransformedDataset(Dataset):
    def __init__(self, x, y, transform):
        self.x = x
        self.y = y.astype(np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img = self.x[idx]
        label = int(self.y[idx])
        img = self.transform(img)
        return img, label

def data_transform_cnn(x, y, mode, transform = "standard"):
    if mode not in {"train", "val", "test"}:
        raise ValueError(
            f"mode must be one of ['train', 'val', 'test'], got {mode}"
        )
    if transform not in {"standard", "aug"}:
        raise ValueError(
            f"transform must be one of ['standard', 'aug'], got {transform}"
        )
    
    standard = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True)
    ]
    aug = [
        v2.RandomRotation(10),
        v2.RandomHorizontalFlip(0.5)
        ]
    norm = [
        v2.Normalize(mean=[0.5], std=[0.5])
    ]

    if mode == "train" and transform == "aug":
            transforms = v2.Compose(standard + aug + norm)
    else:
        transforms = v2.Compose(standard + norm)
    
    return TransformedDataset(x, y, transform = transforms)

def data_extraction_svm(x, transform = "standard"):
    if transform not in {"standard", "HOG"}:
        raise ValueError(
            f"transform must be one of ['standard', 'HOG'], got {transform}"
        )
    
    if transform == "HOG":
        feats = []
        for img in x:
            img = img.astype(np.float32)
            if img.max() > 1.0:
                x = x.astype(np.float32) / 255.0
            feats.append(ski.feature.hog(img))
        x = np.asarray(feats, dtype=np.float32)
    else:
        if x.max() > 1.0:
            x = x.astype(np.float32) / 255.0
    x = x.reshape(x.shape[0], -1).astype(np.float32)
    return x

def fit_scaler_svm(x_train):
    scaler = preprocessing.MinMaxScaler().fit(x_train)
    return scaler

def data_transform_svm(x, scaler):
    x = scaler.transform(x)
    return x


