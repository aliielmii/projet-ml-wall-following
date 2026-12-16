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