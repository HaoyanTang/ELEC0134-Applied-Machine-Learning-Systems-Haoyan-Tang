# ELEC0134-Applied-Machine-Learning-Systems-Haoyan-Tang
This repository contains the implementation and experiments for the AMLS 25/26 assignment.
Two approaches are provided for binary breast cancer classification on BreastMNIST:
- **Model A (Classical ML):** SVM
- **Model B (Deep Learning):** CNN

The project follows a reproducible workflow:
1) Load dataset (MedMNIST/BreastMNIST)  
2) Pre-process / transform data  
3) Train / validate for model selection (hyperparameter search)  
4) Select final model  
5) Run final **test** and report metrics (Accuracy / Precision / Recall / F1)

## 1. Project Structure
```
AMLS_25_26_SN25080867/
├── main.py
├── README.md
├── requirements.txt
├── environment.yml
├── Model_A/
│ ├── experiments/
│ ├── src/
│ └── ...
├── Model_B/
│ ├── experiments/
│ ├── src/
│ └── ...
└── Datasets/
```
## 2. Environment Setup
The project requires conda to set virtual environment for recurrence. 
Make sure the root file is AMLS_25_26_SN25080867 before installing the environment.
```bash
conda env create -f environment.yml
conda activate amls-final
```

## 3. Run Test Results
### Test both models
python main.py
### Test SVM
python main.py --model svm
### Test CNN
python main.py --model cnn

## 4. Report Reference
Follow the following steps to observe the same figures used in the report:
### SVM
1) Open Model_A folder and delete the old experiment results (keep the results_svm folder).
2) Run **validation.py**.
3) Run **evaluation.py**.
4) The figures are generated and stored in the experments folder.

### CNN
1) Open Model_B folder and delete the old experiment results (keep the results_cnn folder).
2) Run **validation.py**.
3) The loss curve is stored in each folder generated.
4) Change the params in **evaluation.py** and run the file.
5) The figures are generated and stored in the experments folder.