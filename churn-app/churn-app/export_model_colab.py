# Tempel sebagai SEL BARU di akhir notebook Part 2 (setelah sel "final_model"), lalu jalankan.
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from google.colab import files

# BalancedGB hanya mengubah proses fit; model yang sudah dilatih identik dengan
# GradientBoostingClassifier biasa. Dikonversi agar bisa dimuat di luar Colab.
clf = final_model.named_steps["clf"]
if type(clf).__name__ == "BalancedGB":
    clf.__class__ = GradientBoostingClassifier

joblib.dump(final_model, "model.pth")
files.download("model.pth")
