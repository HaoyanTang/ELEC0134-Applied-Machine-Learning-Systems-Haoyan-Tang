from sklearn.svm import SVC

def build_svm_model(
    kernel,
    C,
    gamma,
):
    return SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
    )