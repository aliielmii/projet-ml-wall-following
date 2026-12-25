import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Charger les données
df = pd.read_csv("train.csv")

# X = les 24 capteurs, y = la classe à prédire
X = df.drop("class", axis=1)
y = df["class"]

# Séparer : 80% pour apprendre, 20% pour tester
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normaliser les valeurs
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("Lignes pour apprendre :", X_train.shape[0])
print("Lignes pour tester :", X_test.shape[0])
# ===== Entraîner le modèle =====
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("\nRapport :\n", classification_report(y_test, y_pred))
print("Matrice de confusion :\n", confusion_matrix(y_test, y_pred))

# ===== Comparer plusieurs modèles =====
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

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

print("\n===== Comparaison des modeles =====")
print(pd.DataFrame(results).round(3).to_string(index=False))

# ===== Graphiques =====
import matplotlib.pyplot as plt
import seaborn as sns

# Graphique 1 : distribution des classes
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Distribution des classes")
plt.xlabel("Classe")
plt.ylabel("Nombre de lignes")
plt.savefig("distribution_classes.png")
plt.show()

# Graphique 2 : matrice de confusion du Decision Tree
best = models["Decision Tree"]
y_pred_best = best.predict(X_test)

plt.figure(figsize=(5, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_best), annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de confusion - Decision Tree")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.savefig("matrice_confusion.png")
plt.show()