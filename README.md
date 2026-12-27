# Mini-projet Machine Learning : Wall Following

Prédire le mouvement d'un robot qui longe un mur à partir de 24 capteurs ultrasons (5456 mesures).

## Équipe et répartition
| Membre | Partie attribuée |
|---|---|
| Isra Boukhchina | wall_following_2 : classification (avancer) |
| Med Amine Bouali | wall_following_1 : classification (virage serré à droite) |
| Ali | wall_following_3 : classification (virage léger à gauche) |
| Anas Aoun | wall_following : classification à 4 classes |
| Med Beha Boussaidi | wall_following_0 : classification (virage léger à droite) |
| Nermine Ben Amor | régression, clustering et PCA |

Tous : relecture du notebook et présentation.

## Données
| Version | Fichier dans `dataset/` |
|---|---|
| 4 classes | wall_following_4classes.csv |
| Configuration 0 | créée dans le notebook à partir des 4 classes |
| Configuration 1 | wall_following_config1.csv |
| Configuration 2 | wall_following_config2.csv |
| Configuration 3 | wall_following_config3.csv |

Copies en double supprimées : `train0.csv`, `wall_following_0/train.csv`, `wall_following_1/train.csv`.

## Méthodes
- Exploration : statistiques, histogrammes, corrélations, profils par classe
- Prétraitement : split stratifié 80/20 et normalisation
- Classification : régression logistique, KNN, arbre de décision, Random Forest, SVM, XGBoost, ANN
- Régression : régression linéaire, Ridge, Lasso, KNN, arbre de décision, Random Forest, SVR, XGBoost
- Non supervisé : K-Means, DBSCAN, PCA
- Réglage : GridSearchCV

## Résultats principaux
| Version | Meilleur modèle (avant réglage) | F1 |
|---|---|---|
| 4 classes | XGBoost | 0,999 |
| Configuration 0 | XGBoost | 0,994 |
| Configuration 1 | Arbre et Random Forest | 1,000 |
| Configuration 2 | XGBoost | 0,998 |
| Configuration 3 | Random Forest | 0,985 |

Limite : des mesures consécutives très proches se trouvent dans le train et le test, les scores sont probablement optimistes.

## Organisation
- `dataset/` : données
- `notebooks/` : notebook du projet
- `results/` : graphiques et tableaux
- `scripts/` : premiers essais de l'équipe (anciens chemins)
- `report/` : présentation

## Lancer le projet
Installer les bibliothèques avec `uv pip install -r requirements.txt`, puis ouvrir le notebook et cliquer sur Run All.