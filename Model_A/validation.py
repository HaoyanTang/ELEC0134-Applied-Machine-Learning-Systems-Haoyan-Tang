import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.model_selection import cross_validate
from src.visulization.visual_svm_param_selection import visual
import src.data
from pathlib import Path
import os

feature = "NULL"
C_list = np.logspace(-3, 3, 10)
gamma_list = np.logspace(-4, 1, 10)
kernel_list = ["linear", "poly", "rbf", "sigmoid"]
scoring = {
    "acc": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
    }
transforms = ["standard", "aug"]
extractions = ["PCA", "HOG"]
budgets = [0.1, 0.3, 0.5, 0.7, 1.0]

def main():
    for budget in budgets:
        for transform in transforms:
            for extraction in extractions:
                train_x, train_y = src.data.load.data_load_svm("train")
                train_x, train_y = src.data.load.sampling(train_x, train_y, budget)
                train_x, train_y = src.data.transform.data_extraction_svm(train_x, train_y, transform=transform)
                train_x, pca = src.data.transform.train_data_preprocessing(train_x, extraction = extraction)
                scaler = src.data.transform.fit_scaler_svm(train_x)
                train_x = src.data.transform.data_transform_svm(train_x, scaler)
        
                results = []
                for kernel in kernel_list:
                    for C in C_list:
                        if kernel != "linear":
                            for gamma in gamma_list:
                                clf = svm.SVC(kernel = kernel, C = C, gamma= gamma)
                                cv_score = cross_validate(clf, train_x, train_y, cv = 5, scoring=scoring, n_jobs=-1, return_train_score = True)
                                row = {
                                    "kernel": kernel,
                                    "C": C,
                                    "gamma": gamma,
                                    
                                    "test_acc_mean": np.mean(cv_score["test_acc"]),
                                    "test_acc_std": np.std(cv_score["test_acc"]),
                                    "test_precision_mean": np.mean(cv_score["test_precision"]),
                                    "test_precision_std": np.std(cv_score["test_precision"]),
                                    "test_recall_mean": np.mean(cv_score["test_recall"]),
                                    "test_recall_std": np.std(cv_score["test_recall"]),
                                    "test_f1_mean": np.mean(cv_score["test_f1"]),
                                    "test_f1_std": np.std(cv_score["test_f1"]),
                                    
                                    "train_acc_mean": np.mean(cv_score["train_acc"]),
                                    "train_acc_std": np.std(cv_score["train_acc"]),
                                    "train_precision_mean": np.mean(cv_score["train_precision"]),
                                    "train_precision_std": np.std(cv_score["train_precision"]),
                                    "train_recall_mean": np.mean(cv_score["train_recall"]),
                                    "train_recall_std": np.std(cv_score["train_recall"]),
                                    "train_f1_mean": np.mean(cv_score["train_f1"]),
                                    "train_f1_std": np.std(cv_score["train_f1"]),

                                    "fit_time_mean": np.mean(cv_score["fit_time"]),
                                    "fit_time_std": np.std(cv_score["fit_time"]),
                                    }
                                results.append(row)
                        else:
                            clf = svm.SVC(kernel = kernel, C = C)
                            cv_score = cross_validate(clf, train_x, train_y, cv = 5, scoring=scoring, n_jobs=-1, return_train_score = True)
                            row = {
                                    "kernel": kernel,
                                    "C": C,
                                    "gamma": 1,
                                    
                                    "test_acc_mean": np.mean(cv_score["test_acc"]),
                                    "test_acc_std": np.std(cv_score["test_acc"]),
                                    "test_precision_mean": np.mean(cv_score["test_precision"]),
                                    "test_precision_std": np.std(cv_score["test_precision"]),
                                    "test_recall_mean": np.mean(cv_score["test_recall"]),
                                    "test_recall_std": np.std(cv_score["test_recall"]),
                                    "test_f1_mean": np.mean(cv_score["test_f1"]),
                                    "test_f1_std": np.std(cv_score["test_f1"]),
                                    
                                    "train_acc_mean": np.mean(cv_score["train_acc"]),
                                    "train_acc_std": np.std(cv_score["train_acc"]),
                                    "train_precision_mean": np.mean(cv_score["train_precision"]),
                                    "train_precision_std": np.std(cv_score["train_precision"]),
                                    "train_recall_mean": np.mean(cv_score["train_recall"]),
                                    "train_recall_std": np.std(cv_score["train_recall"]),
                                    "train_f1_mean": np.mean(cv_score["train_f1"]),
                                    "train_f1_std": np.std(cv_score["train_f1"]),

                                    "fit_time_mean": np.mean(cv_score["fit_time"]),
                                    "fit_time_std": np.std(cv_score["fit_time"]),
                                    }
                            results.append(row)
                result_df = pd.DataFrame(results)
                csvname = transform + extraction + str(int(budget*100)) + "pct.csv"
                imgname = transform + extraction + str(int(budget*100)) + "pct.png"
                result_df.to_csv(os.path.join(r"Model_A\experiments\results_svm",csvname))
    
if __name__ == "__main__":
    main()