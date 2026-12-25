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



def quality(true, pred):
    f1 = f1_score(true, pred, average="macro", labels=classes)
    return [accuracy_score(true, pred),
            balanced_accuracy_score(true, pred), f1]

metrics = ["accuracy", "balanced accuracy", "macro-F1"]


print("Вложенная перекрёстная проверка (Nested CV)")
# Для XGBoost нужны целочисленные метки

"""
Внешний цикл (оценка):
  для каждого внешнего фолда:
    train_outer, test_outer = split
    Внутренний цикл (подбор гиперпараметров):
      GridSearchCV на train_outer с внутренней CV
      => best_estimator_
    Оценка best_estimator_ на test_outer (test_outer не участвовал ни в подборе, ни в обучении)
"""

y_codes = y.map(dict(zip(classes, range(3)))) # 0, 1, 2
# 
logo = GroupKFold(n_splits=5)
# Определяем модели и сетки параметров
models_config = [
    {
        "name": "логистическая регрессия",
        "model": LogisticRegression(max_iter=5000, random_state=1),
        "grid": {"model__C": [0.01, 0.1, 1, 10, 100]},
        "target": y
    },
    {
        "name": "дерево решений",
        "model": DecisionTreeClassifier(random_state=1),
        "grid": {"model__max_depth": [2, 3, 4, None]},
        "target": y
    },
    {
        "name": "SVM",
        "model": SVC(random_state=1),
        "grid": {
            "model__kernel": ["linear", "rbf"],
            "model__C": [0.1, 1, 10, 100],
            "model__gamma": ["scale", 0.001, 0.01]
        },
        "target": y
    },
    {
        "name": "случайный лес",
        "model": RandomForestClassifier(n_estimators=300, random_state=1),
        "grid": {"model__max_features": ["sqrt", 0.2]},
        "target": y
    },
    {
        "name": "XGBoost",
        "model": XGBClassifier(n_estimators=200, learning_rate=0.1,
                               random_state=1),
        "grid": {"model__max_depth": [2, 3, 4]},
        "target": y_codes
    }
]

best_params_per_model = {}  
results_table = []
all_predictions = {}
for config in models_config:
    name = config["name"]
    model = config["model"]
    grid = config["grid"]
    target = config["target"]
    print(f"Модель: {name}")
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif)),
        ("model", model)
    ])
    
    # Добавляем перебор числа признаков
    params = {"select__k": [50, 200, 500, "all"], **grid}
        # Массив для хранения предсказаний на тестовых фолдах
    pred_nested = np.empty(len(y), dtype=object)
     # Внутренний цикл
    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        print(f"  Фолд {fold_idx + 1}/5...", end=" ")
        # Разбиваем данные на обучающую и тестовую части
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = target.iloc[train_idx], target.iloc[test_idx]
        groups_train = groups.iloc[train_idx]
 # Внутренний цикл: GridSearchCV на обучающей части
        gs = GridSearchCV(pipe, params, cv=logo, scoring="f1_macro",
                          n_jobs=-1, return_train_score=False)
        gs.fit(X_train, y_train, groups=groups_train)
        best_params_per_model.setdefault(name, []).append(gs.best_params_)
# Предсказание на тестовой части (которая не участвовала ни в подборе, ни в обучении)
        pred_nested[test_idx] = gs.predict(X_test)
        print(f"best macro-F1 (внутренний): {gs.best_score_:.3f}")
    if name in ["XGBoost"]: # для XGBoost декодируй предсказания обратно в строки
        pred_nested = np.array(classes)[pred_nested.astype(int)]
    all_predictions[name] = pred_nested #  предсказания
    metrics_values = quality(y, pred_nested) # метрики
    # Собираем результаты
    row = {"модель": name}
    for metric_name, value in zip(metrics, metrics_values):
        row[metric_name] = value
    results_table.append(row)
    print(f"\nИтоговые метрики (внешняя оценка):")
    print(f"  accuracy: {metrics_values[0]:.3f}")
    print(f"  balanced accuracy: {metrics_values[1]:.3f}")
    print(f"  macro-F1: {metrics_values[2]:.3f}")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y, pred_nested,
                                            xticks_rotation=30,
                                            ax=ax)
    ax.set_title(f"Матрица ошибок: {name}\n(вложенная перекрёстная проверка)")
    plt.tight_layout()
    plt.savefig(f"Figures/nested_cv_{name.replace(' ', '_')}_confusion.png",
                dpi=300, bbox_inches="tight")

print("Параметры, выбранные на каждом внешнем фолде (nested CV)")
for name, params_list in best_params_per_model.items():
    print(f"\n{name}:")
    for i, p in enumerate(params_list, 1):
        print(f"  фолд {i}: {p}")

# symclatron для сравнения
short = lambda s: (s.str.replace("Symbiont;", "")
                   .str.lower()
                   .str.replace("obligate-", ""))
pred_sym = short(sym["classification"])
sym_metrics = quality(y, pred_sym)
row_sym = {"модель": "symclatron"}
for metric_name, value in zip(metrics, sym_metrics):
    row_sym[metric_name] = value
results_table.append(row_sym)

# 
print("-" * 60)
print("Итоговая таблица сравнения моделей")
results_df = pd.DataFrame(results_table)
print(results_df.round(3).to_string(index=False))
results_df.to_csv("Figures/models_metrics.csv",
                       encoding="utf-8-sig")



# Лучшая модель (исключая symclatron)
winner_idx = results_df[results_df["модель"] != "symclatron"]["macro-F1"].idxmax()
winner_name = results_df.loc[winner_idx, "модель"]
winner_pred = all_predictions[winner_name]
print(f"Лучшая модель: {winner_name}")
print(f"macro-F1: {results_df.loc[winner_idx, 'macro-F1']:.3f}")





# Ошибки по типам
phylum = genomes["phylum"]
top = phylum.value_counts().index[:6] # Топ-6 типов для анализа ошибок
phylum_top = phylum.where(phylum.isin(top), "другие") 

# Не делаем, так как уже сделали в "пессимистичном" цикле
# pred = cross_val_predict(gs.best_estimator_, X, target, cv=logo, groups=groups)


rate = pd.DataFrame({"ошибка": winner_pred != y, "тип": phylum_top})
print("\nОшибки лучшей модели по типам:")
errors_by_phylum = rate.groupby("тип")["ошибка"].agg(["sum", "size", "mean"])
errors_by_phylum.columns = ["число ошибок", "всего геномов", "доля ошибок"]
errors_by_phylum = errors_by_phylum.sort_values("доля ошибок", ascending=False)
print(errors_by_phylum.to_string())

print("\n\nСравнение ошибок лучшей модели и symclatron:")
confusion_errors = pd.crosstab(winner_pred != y, pred_sym != y,
                               rownames=[f"{winner_name} ошибка"],
                               colnames=["symclatron ошибка"])


"""
Ошибки лучшей модели по типам:
                 число ошибок  всего геномов  доля ошибок
тип                                                      
Cyanobacteriota             7             20     0.350000
Pseudomonadota             28            131     0.213740
Bacteroidota                1              8     0.125000
другие                      4             49     0.081633
Actinomycetota              0              9     0.000000
Chlamydiota                 0             13     0.000000
Mycoplasmatota              0             20     0.000000
"""


# True/False: logreg ошиблась, symclatron — нет
"""
Сравнение ошибок лучшей модели и symclatron:
symclatron ошибка               False  True 
логистическая регрессия ошибка              
False                             208      2
True                               32      8
"""
print(confusion_errors)
