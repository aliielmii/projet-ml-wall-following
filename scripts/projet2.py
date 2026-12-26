import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

# 1. Chargement
df = pd.read_csv("train2.csv")
print("Taille :", df.shape)
print(df["class"].value_counts())
print("Valeurs manquantes :", df.isnull().sum().sum())

# Graphique : distribution des classes
plt.figure()
sns.countplot(x="class", data=df)
plt.title("Distribution des classes - wall_following_2")
plt.savefig("distribution_classes_2.png")
plt.close()

# 2. Séparation X / y puis train / test
X = df.drop("class", axis=1)
y = df["class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Normalisation
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# 4. Modèles
modeles = {
    "Régression logistique": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

meilleur_nom, meilleur_pred, meilleur_score = None, None, 0

for nom, modele in modeles.items():
    modele.fit(X_train_s, y_train)
    pred = modele.predict(X_test_s)
    acc = accuracy_score(y_test, pred)
    print("\n====", nom, "====")
    print("Accuracy :", acc)
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred))
    if acc > meilleur_score:
        meilleur_nom, meilleur_pred, meilleur_score = nom, pred, acc

# 5. Matrice de confusion du meilleur modèle
print("\nMeilleur modèle :", meilleur_nom, "-", round(meilleur_score, 4))
ConfusionMatrixDisplay.from_predictions(y_test, meilleur_pred)
plt.title(f"Matrice de confusion - {meilleur_nom} (wall_following_2)")
plt.savefig("matrice_confusion_2.png")
plt.close()