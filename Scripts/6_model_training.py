# 6_model_training.py
#  pip install xgboost       
# Этап 4.6: Классификация и подбор гиперпараметров

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (ConfusionMatrixDisplay,
                             accuracy_score,
                             balanced_accuracy_score,
                             f1_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier

# загрузка
print("Загрузка данных с GitHub...")
genomes = pd.read_csv(
    "https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/genomes.tsv",
    sep="\t", index_col="genome"
)
stats = pd.read_csv(
    "https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/genome_stats.tsv",
    sep="\t", index_col="genome"
)
bits = pd.read_csv(
    "https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/og_bitscores.tsv",
    sep="\t", index_col=0
)
sym = pd.read_csv(
    "https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/symclatron.tsv",
    sep="\t", index_col=0
)
prov = pd.read_csv(
    "https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/label_provenance.tsv",
    sep="\t", index_col=0
)
og_info = pd.read_csv(
    "https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/og_info.tsv",
    sep="\t", index_col=0
)

# классы
classes = ["free-living", "host-associated", "intracellular"]
y = genomes["lifestyle"]
groups = genomes["genus"]
present = bits >= 20
X = np.log1p(bits.loc[:, present.sum(axis=0) >= 10])

# Для XGBoost нужны целочисленные метки
y_codes = y.map(dict(zip(classes, range(3)))) # 0, 1, 2
# 
logo = GroupKFold(n_splits=5)
# Число отбираемых групп и гиперпараметры модели подбираю перебором по сетке
def search(model, grid, target):
    pipe = Pipeline([
        ("scale", StandardScaler()), # масштабирование
        ("select", SelectKBest(f_classif)), # отбор ортологических групп
        ("model", model) 
    ])
    params = {"select__k": [50, 200, 500, "all"], **grid} #  перебор числа отбираемых признаков
    gs = GridSearchCV(
        pipe, params, cv=logo,
        scoring="f1_macro", n_jobs=-1 # с групповой проверкой по родам в качестве внутренней и по метрике macro-F1
    )
    gs.fit(X, target, groups=groups)
    return gs

# Обучение и подбор гиперпараметров
print("-" * 60)
print("Обучение моделей с подбором гиперпараметров")
print("\n1. Логистическая регрессия")
lr = search(
    LogisticRegression(max_iter=5000, random_state=1),
    {"model__C": [0.01, 0.1, 1, 10, 100]},
    y
)

print("\n2. Дерево решений")
dt = search(
    DecisionTreeClassifier(random_state=1),
    {"model__max_depth": [2, 3, 4, None]},
    y
)

print("\n3. SVM")
svm = search(
    SVC(random_state=1),
    {
        "model__kernel": ["linear", "rbf"],
        "model__C": [0.1, 1, 10, 100],
        "model__gamma": ["scale", 0.001, 0.01]
    },
    y
)

print("\n4. Случайный лес")
rf = search(
    RandomForestClassifier(n_estimators=300, random_state=1),
    {"model__max_features": ["sqrt", 0.2]},
    y
)

print("5. Градиентный бустинг")
boost = XGBClassifier(
    n_estimators=200, learning_rate=0.1,
    random_state=1)
xgb = search(boost, {"model__max_depth": [2, 3, 4]}, y_codes)

# Резы
models = [
    ("логистическая регрессия", lr, y),
    ("дерево решений", dt, y),
    ("SVM", svm, y),
    ("случайный лес", rf, y),
    ("XGBoost", xgb, y_codes)
]

print("\n" + "-" * 60)
print("Результаты подбора гиперпараметров")
results_table = []
for name, gs, target in models:
    best_score = gs.best_score_
    best_params = gs.best_params_
    results_table.append({
        "модель": name,
        "best_macro-F1": best_score,
        "best_params": str(best_params)
    })
    print(f"\n{name}:")
    print(f"  Лучший macro-F1: {best_score:.3f}")
    print(f"  Лучшие параметры: {best_params}")
results_df = pd.DataFrame(results_table)
# 

# Анализ лучших гиперпараметров
print("-" * 60)
# вывод:
print(f"Лучшая модель по macro-F1: {results_df.loc[results_df['best_macro-F1'].idxmax(), 'модель']}")
print(f"Лучший macro-F1: {results_df['best_macro-F1'].max():.3f}")

