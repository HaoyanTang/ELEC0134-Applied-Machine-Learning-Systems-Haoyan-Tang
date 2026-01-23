import medmnist
from medmnist import INFO, Evaluator
import numpy as np
import dataset_without_pytorch
from dataset_without_pytorch import get_loader
from sklearn.model_selection import StratifiedShuffleSplit

def data_load_svm(data_type):
    if data_type not in {"train", "test"}:
        raise ValueError(
            f"data_type must be one of ['train', 'test'], got {data_type}"
        )
    data_flag = 'breastmnist'
    download = True
    info = INFO[data_flag]
    DataClass = getattr(dataset_without_pytorch, info['python_class'])
    if data_type == "train":
        dataset_train = DataClass(split=f'{data_type}', download=download)
        dataset_val = DataClass(split='val', download=download)
        x = np.concatenate(
            [dataset_train.imgs, dataset_val.imgs],
            axis=0
        )

        y = np.concatenate(
            [dataset_train.labels, dataset_val.labels],
            axis=0
        ) 
    else:
        dataset_train = DataClass(split=f'{data_type}', download=download)
        x = dataset_train.imgs
        y = dataset_train.labels 
    y = y.ravel()   
    return x, y

def sampling(x, y, ratio):
    if ratio != 1.0:
        sss = StratifiedShuffleSplit(
            n_splits=1,
            train_size=ratio,
            random_state=0
        )
        idx, _ = next(sss.split(x, y))
        return x[idx], y[idx]
    else:
        return x, y
