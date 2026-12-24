import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. Charger et explorer les donnees
df = pd.read_csv("train.csv")
print("Dimensions :", df.shape)
print("Valeurs manquantes :", df.isna().sum().sum())
print(df["class"].value_counts().sort_index())

df["class"].value_counts().sort_index().plot(kind="bar")
plt.title("Distribution des classes")
plt.xlabel("Classe")
plt.ylabel("Nombre d'exemples")
plt.tight_layout()
plt.savefig("distribution_classes_4.png")
plt.close()

# 2. Separer les donnees : 80 % entrainement, 20 % test
X = df.drop(columns="class")
y = df["class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Entrainer et evaluer deux modeles
modeles = {
    "Regression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "Random Forest": make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=100, random_state=42)),
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, (nom, modele) in zip(axes, modeles.items()):
    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n=== {nom} ===")
    print(f"Accuracy : {acc:.4f} ({(y_pred != y_test).sum()} erreurs sur {len(y_test)})")
    print(classification_report(y_test, y_pred, digits=3))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, colorbar=False)
    ax.set_title(f"{nom} ({acc:.1%})")

plt.tight_layout()
plt.savefig("matrice_confusion_4.png")
plt.close()
