import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.model_selection import cross_validate
from sklearn import metrics
import src.data
from pathlib import Path
import os

def run_test():
    feature = "NULL"
    C = 2.2
    gamma = 6e-2
    kernel = "rbf"
    scoring = {
        "acc": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1"
        }
    transform = "aug"
    extraction = "HOG"
    budget = 0.7

    train_x, train_y = src.data.load.data_load_svm("train")
    train_x, train_y = src.data.load.sampling(train_x, train_y, budget)
    train_x, train_y = src.data.transform.data_extraction_svm(train_x, train_y, transform=transform)
    train_x, pca = src.data.transform.train_data_preprocessing(train_x, extraction = extraction)
    scaler = src.data.transform.fit_scaler_svm(train_x)
    train_x = src.data.transform.data_transform_svm(train_x, scaler)
    
    test_x, test_y = src.data.load.data_load_svm("test")
    test_x, pca = src.data.transform.train_data_preprocessing(test_x, extraction = extraction)
    test_x = src.data.transform.data_transform_svm(test_x, scaler)

    clf = svm.SVC(kernel = kernel, C = C, gamma= gamma)
    clf.fit(train_x, train_y)
    test_pred = clf.predict(test_x)
    test_acc = metrics.accuracy_score(test_y, test_pred)
    test_recall = metrics.recall_score(test_y, test_pred)
    test_f1 = metrics.f1_score(test_y, test_pred)
    test_prec = metrics.precision_score(test_y, test_pred)

    print("=" * 60)
    print("Final Test Evaluation Metrics (SVM)")
    print("-" * 60)
    print(f"Accuracy  : {test_acc:.4f}")
    print(f"Precision : {test_prec:.4f}")
    print(f"Recall    : {test_recall:.4f}")
    print(f"F1-score  : {test_f1:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    run_test()