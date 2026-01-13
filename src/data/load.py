import medmnist
from medmnist import INFO, Evaluator
import numpy as np
import dataset_without_pytorch
from dataset_without_pytorch import get_loader

def data_load_svm(data_type):
    if data_type not in {"train", "val", "test"}:
        raise ValueError(
            f"data_type must be one of ['train', 'val', 'test'], got {data_type}"
        )
    data_flag = 'breastmnist'
    download = True
    info = INFO[data_flag]
    DataClass = getattr(dataset_without_pytorch, info['python_class'])
    dataset = DataClass(split=f'{data_type}', download=download)
    x = dataset.imgs
    y = dataset.labels
    y = y.ravel()   
    return x, y

def data_load_cnn(data_type):
    if data_type not in {"train", "val", "test"}:
        raise ValueError(
            f"data_type must be one of ['train', 'val', 'test'], got {data_type}"
        )
    data_flag = 'breastmnist'
    download = True
    info = INFO[data_flag]
    DataClass = getattr(medmnist, info['python_class'])
    dataset = DataClass(split=f'{data_type}', download=download)
    x = dataset.imgs
    y = dataset.labels
    y = y.ravel() 
    return x, y, info


# train_x, train_y = acquiring_np_array("train")
# val_x, val_y = acquiring_np_array("val")
# test_x, test_y = acquiring_np_array("test")
