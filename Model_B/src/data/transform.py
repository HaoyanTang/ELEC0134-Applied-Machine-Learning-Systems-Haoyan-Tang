from torchvision.transforms import v2
import torch
import numpy as np
from torch.utils.data import Dataset
import sklearn
from sklearn import preprocessing
import skimage as ski
from sklearn.decomposition import PCA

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
        v2.RandomRotation(15),
        v2.GaussianBlur(kernel_size=3, sigma=0.7),
        ]
    norm = [
        v2.Normalize(mean=[0.5], std=[0.5])
    ]

    if mode == "train" and transform == "aug":
            transforms = v2.Compose(standard + aug + norm)
    else:
        transforms = v2.Compose(standard + norm)
    
    return TransformedDataset(x, y, transform = transforms)




