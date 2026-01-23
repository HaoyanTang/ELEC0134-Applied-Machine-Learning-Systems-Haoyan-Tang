from src.visulization.visual_svm_param_selection import aug_visual 
from src.visulization.budget import budget_plot 
transforms = ["standard", "aug"]
extractions = ["PCA", "HOG"]
budgets = [0.1, 0.3, 0.5, 0.7, 1.0]

for budget in budgets:
        for transform in transforms:
            for extraction in extractions:
                csvname = transform + extraction + str(int(budget*100)) + "pct.csv"
                imgname = transform + extraction + str(int(budget*100)) + "pct.png"
                aug_visual(csvname, imgname)

budget_plot()