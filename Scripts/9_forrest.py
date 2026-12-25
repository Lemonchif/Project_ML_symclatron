
# 7_model_training_AND_vs_symclatron.py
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

y_codes = y.map(dict(zip(classes, range(3)))) # 0, 1, 2
# 
logo = GroupKFold(n_splits=5)
# ==============================================================================
# СЛУЧАЙНЫЙ ЛЕС: ВАЖНОСТЬ ПРИЗНАКОВ ЧЕРЕЗ ВЛОЖЕННУЮ CV
# ==============================================================================
print("\n" + "=" * 60)
print("Случайный лес: feature_importances_ через вложенную CV")
print("=" * 60)

from sklearn.ensemble import RandomForestClassifier

# Определяем модель и сетку параметров для случайного леса
pipe_rf = Pipeline([
    ("scale", StandardScaler()),
    ("select", SelectKBest(f_classif)),
    ("model", RandomForestClassifier(n_estimators=300, random_state=1))
])

params_rf = {
    "select__k": [50, 200, 500, "all"],
    "model__max_features": ["sqrt", 0.2]
}

# Словарь для накопления важности по всем признакам
# Ключ: название признака, значение: [сумма важности, число фолдов, где признак был выбран]
rf_importance_accum = {}

print("Выполняется вложенная перекрёстная проверка для случайного леса...")
for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    print(f"  Фолд {fold_idx + 1}/5...", end=" ")
    
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    
    # Внутренний цикл: GridSearchCV
    gs_rf = GridSearchCV(pipe_rf, params_rf, cv=logo, scoring="f1_macro",
                         n_jobs=-1, return_train_score=False)
    gs_rf.fit(X_train, y_train, groups=groups_train)
    
    # Извлекаем информацию о выбранных признаках и их важности
    best_pipe = gs_rf.best_estimator_
    selected_mask = best_pipe["select"].get_support()
    selected_features_rf = X.columns[selected_mask]
    importances_rf = best_pipe["model"].feature_importances_
    
    print(f"best macro-F1: {gs_rf.best_score_:.3f}, "
          f"признаков: {len(selected_features_rf)}")
    
    # Накапливаем важность
    for feat, imp in zip(selected_features_rf, importances_rf):
        if feat not in rf_importance_accum:
            rf_importance_accum[feat] = [0.0, 0]
        rf_importance_accum[feat][0] += imp
        rf_importance_accum[feat][1] += 1

# Усредняем важность по числу фолдов, где признак был выбран
rf_importance_final = {}
for feat, (total_imp, count) in rf_importance_accum.items():
    rf_importance_final[feat] = total_imp / count

# Преобразуем в Series
rf_importance = pd.Series(rf_importance_final)
rf_importance = rf_importance.sort_values(ascending=False)

print(f"\nВсего признаков, выбранных хотя бы раз: {len(rf_importance)}")

# ==============================================================================
# ТОП-20 ПРИЗНАКОВ СЛУЧАЙНОГО ЛЕСА
# ==============================================================================
print("\n" + "=" * 60)
print("Топ-20 важных групп по случайному лесу")
print("=" * 60)

rf_top_20 = rf_importance.nlargest(20).index
show_rf = og_info.loc[rf_top_20, ["product", "product_kind", "n_genomes_detected"]].copy()
show_rf["importance"] = rf_importance.loc[rf_top_20]
show_rf = show_rf.sort_values("importance", ascending=False)

print(show_rf.round(4).to_string())

### Белки не те, что в логрегресии. Почему?? Разделение скорее по филогении или неверное?