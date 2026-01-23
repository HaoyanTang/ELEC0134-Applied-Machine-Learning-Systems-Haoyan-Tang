from torchvision.transforms import v2
import torch
import numpy as np
from torch.utils.data import Dataset
import sklearn
from sklearn import preprocessing
import skimage as ski
from sklearn.decomposition import PCA

def data_extraction_svm(x, y, transform = "standard"):
    if transform not in {"standard", "aug"}:
        raise ValueError(
            f"transform must be one of ['standard', 'aug'], got {transform}"
        )
    
    if x.max() > 1.0:
        x = x.astype(np.float32) / 255.0
    if transform == "aug":
        rng = np.random.default_rng(seed=1)
        feats = []
        for img in x:
            img = img.astype(np.float32)
            rotate_angle = rng.uniform(-15, 15)
            feats.append(ski.transform.rotate(img, angle=rotate_angle, resize=False, mode="edge", preserve_range=True))
            feats.append(ski.filters.gaussian(img, sigma=0.7, preserve_range=True))
        x = np.asarray(feats, dtype=np.float32)
        y = np.repeat(y, 2)
        idx = rng.choice(len(x), size=len(x)//2, replace=False)
        x = x[idx]
        y = y[idx]
    else:
        x = np.asarray(x, dtype=np.float32)
    return x, y

def fit_scaler_svm(x_train):
    scaler = preprocessing.MinMaxScaler().fit(x_train)
    return scaler

def data_transform_svm(x, scaler):
    x = scaler.transform(x)
    return x

def train_data_preprocessing(x, extraction = "PCA"):
    if extraction not in {"PCA", "HOG"}:
        raise ValueError(
            f"transform must be one of ['PCA', 'HOG'], got {extraction}"
        )
    feats = []
    if extraction == "PCA":
        x = x.reshape(x.shape[0], -1).astype(np.float32)
        pca = PCA(random_state=0)
        x_train_pca = pca.fit_transform(x)
        return x_train_pca, pca
    else:
        for img in x:
            feats.append(ski.feature.hog(img,
                orientations=9,
                pixels_per_cell=(7, 7),
                cells_per_block=(2, 2),
                block_norm="L2-Hys",
                feature_vector=True))
        x = np.asarray(feats, dtype=np.float32)
        return x, None



