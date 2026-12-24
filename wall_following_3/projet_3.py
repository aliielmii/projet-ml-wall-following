import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

# 1. Charger les données
df = pd.read_csv("train_3.csv")
print("Taille :", df.shape)
print("Valeurs manquantes :", df.isnull().sum().sum())
print(df["class"].value_counts())

# 2. Séparer X (capteurs) et y (classe)
X = df.drop("class", axis=1)
y = df["class"]

# 3. Apprentissage 80% / Test 20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Normalisation
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Comparer les 4 modèles
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
}

results = []
for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    results.append({
        "Modele": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    })

print("\n===== Comparaison des modeles (wall_following_3) =====")
results_df = pd.DataFrame(results).round(3)
print(results_df.to_string(index=False))

# 6. Graphiques
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Distribution des classes - wall_following_3")
plt.xlabel("Classe")
plt.ylabel("Nombre de lignes")
plt.savefig("distribution_classes_3.png")
plt.show()

best_name = results_df.sort_values("F1", ascending=False).iloc[0]["Modele"]
y_pred_best = models[best_name].predict(X_test)

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_best), annot=True, fmt="d", cmap="Blues")
plt.title(f"Matrice de confusion - {best_name}")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.savefig("matrice_confusion_3.png")
plt.show()