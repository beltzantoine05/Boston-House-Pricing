# 🏠 Kaggle House Prices - Advanced Regression Techniques

Ce dépôt contient ma solution pour la célèbre compétition Kaggle [House Prices - Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques). L'objectif est de prédire le prix de vente final de maisons situées à Ames, dans l'Iowa, en utilisant 79 variables explicatives.

🏆 **Résultat de ma première soumission :**
* **Score (RMSE) :** 0.12733
* **Classement :** 902 / 3878 (Top 25%)

## 🛠️ Stack Technique

* **Langage :** Python 3
* **Manipulation de données :** Pandas, NumPy
* **Machine Learning :** Scikit-Learn, XGBoost
* **Optimisation des Hyperparamètres :** Optuna
* **Évaluation :** Validation Croisée (K-Fold)

## 🧠 Méthodologie & Pipeline

Pour atteindre ce score, j'ai mis en place un pipeline de Machine Learning robuste, visant à éviter toute fuite de données (*data leakage*) et à traiter proprement les valeurs aberrantes ou manquantes.

### 1. Prétraitement des données (Preprocessing)
L'analyse approfondie du `data_description.txt` a permis de comprendre que la majorité des valeurs manquantes (`NaN`) n'étaient pas de vraies données manquantes, mais l'absence d'un équipement (pas de piscine, pas de garage, etc.).
* **Variables Numériques :** Imputation par la médiane.
* **Variables Catégorielles (Nominales) :** Imputation par "None" et encodage via `OneHotEncoder`.
* **Variables Ordinales (Qualité) :** Imputation par "None" et encodage via `OrdinalEncoder` en respectant strictement l'ordre logique (ex: Poor < Fair < Typical < Good < Excellent).

### 2. Modélisation et Transformation
* **Cible (Target) :** Le prix de vente (`SalePrice`) étant asymétrique, j'ai appliqué une transformation logarithmique (`np.log1p`) avant l'entraînement pour réduire l'impact des valeurs extrêmes, puis une transformation inverse (`np.expm1`) pour les prédictions finales.
* **Algorithme :** Utilisation de **XGBoost** (`XGBRegressor`).
* **Pipelines :** Intégration de toutes les étapes de prétraitement et du modèle dans un `Pipeline` et `ColumnTransformer` de scikit-learn.

### 3. Optimisation Bayésienne
Au lieu d'utiliser un simple `GridSearchCV`, j'ai implémenté **Optuna** pour réaliser une recherche bayésienne des meilleurs hyperparamètres (nombre d'estimateurs, taux d'apprentissage, profondeur maximale, etc.) couplée à une validation croisée à 5 plis (`KFold`).
