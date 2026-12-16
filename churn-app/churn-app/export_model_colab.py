import joblib
from sklearn.ensemble import GradientBoostingClassifier
from google.colab import files

if type(clf).__name__ == "BalancedGB":
    clf.__class__ = GradientBoostingClassifier

joblib.dump(final_model, "model.pth")
files.download("model.pth")
