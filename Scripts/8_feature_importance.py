# 8_feature_importance.py
# Этап 4.8: Информативные ортологические группы

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import statsmodels.api as sm
from statsmodels.base.model import GenericLikelihoodModel
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, f1_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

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

#4.7
logo = GroupKFold(n_splits=5)

# Определяем модель и сетку параметров
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("select", SelectKBest(f_classif)),
    ("model", LogisticRegression(max_iter=5000, random_state=1))
])

params = {
    "select__k": [50, 200, 500, "all"],
    "model__C": [0.01, 0.1, 1, 10, 100]
}

# Массив для хранения предсказаний на тестовых фолдах
pred_nested = np.empty(len(y), dtype=object)
best_params_list = []




print("Выполняется вложенная перекрёстная проверка...")
for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]
    gs = GridSearchCV(pipe, params, cv=logo, scoring="f1_macro",
                      n_jobs=-1, return_train_score=False)
    gs.fit(X_train, y_train, groups=groups_train)
    best_params_list.append(gs.best_params_)
    pred_nested[test_idx] = gs.predict(X_test)

# Сохраняем предсказания
metrics_values = quality(y, pred_nested)


print("Статистический анализ коэффициентов")

# Для статистического анализа обучаем модель на всех данных
# Используем лучшие параметры из последнего фолда
best_params = best_params_list[-1]
print(f"Лучшие параметры: {best_params}")

# преобразования
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
selector = SelectKBest(f_classif, k=best_params["select__k"])
X_selected = selector.fit_transform(X_scaled, y)

# названия отобранных признаков
selected_mask = selector.get_support()
selected_features = X.columns[selected_mask]
print(f"Отобрано признаков: {len(selected_features)}")

# Для многоклассовой логистической регрессии sklearn использует one-vs-rest
# Обучаем модель
lr = LogisticRegression(max_iter=5000, C=best_params["model__C"], random_state=1)
lr.fit(X_selected, y)

# ДИ через бутстрэп
# Бинарная классификация для каждого класса против остальных
print("\nСтатистический анализ для каждого класса (one-vs-rest):")
# для расчёта p-значений и ДИ через bootstrap
def bootstrap_confidence_intervals(model, X, y, n_bootstrap=1000, alpha=0.05):
    n_samples = X.shape[0]
    n_features = X.shape[1]
    coef_samples = []
    y_array = y.to_numpy() if hasattr(y, 'to_numpy') else y #  pandas Series в numpy массив для позиционной индексации
    for _ in range(n_bootstrap):
        # Сэмплирование с заменой
        indices = np.random.choice(n_samples, n_samples, replace=True)
        X_boot = X[indices]  # X уже numpy array
        y_boot = y_array[indices]  # используем numpy массив
        model_boot = LogisticRegression(max_iter=5000, C=model.C, random_state=1) # Обучаем модель
        model_boot.fit(X_boot, y_boot)
        coef_samples.append(model_boot.coef_) # коэффициенты «один класс против остальных»
    coef_samples = np.array(coef_samples)  
    # ДИ
    lower = np.percentile(coef_samples, 100 * alpha / 2, axis=0)
    upper = np.percentile(coef_samples, 100 * (1 - alpha / 2), axis=0)
    return lower, upper

# Для каждого класса проводим анализ
all_stats = []

for class_idx, class_name in enumerate(lr.classes_): # для каждого класса обучили отдельную бинарную логрегрессию
    print(f"\n Класс: {class_name}")
    y_binary = (y == class_name).astype(int)
    lr_binary = LogisticRegression(max_iter=5000, C=best_params["model__C"], random_state=1)  # Обучаем бинарную модель
    lr_binary.fit(X_selected, y_binary)    
    coef = lr_binary.coef_[0]    
    lower, upper = bootstrap_confidence_intervals(lr_binary, X_selected, y_binary, 
                                                   n_bootstrap=500, alpha=0.05) # ДИ через bootstrap
    lower = lower[0]
    upper = upper[0]
    
    # Вычисляем p-значения (упрощённо: если 0 не в ДИ, то p < 0.05) Это не настоящие p-value, а приближение
    # Для более точных p-значений используем Wald test
    se = (upper - lower) / (2 * 1.96)  # Стандартная ошибка из ДИ
    z_scores = coef / se
    from scipy.stats import norm
    p_values = 2 * (1 - norm.cdf(np.abs(z_scores)))
    
    # Создаём таблицу
    stats_df = pd.DataFrame({
        "признак": selected_features,
        "коэффициент": coef,
        "нижняя граница ДИ": lower,
        "верхняя граница ДИ": upper,
        "p-значение": p_values
    })
    stats_df["значимый"] = (stats_df["p-значение"] < 0.05) & \
                           ~((stats_df["нижняя граница ДИ"] <= 0) & 
                             (stats_df["верхняя граница ДИ"] >= 0))
    # Сортируем по абсолютному значению коэффициента
    stats_df = stats_df.sort_values("коэффициент", key=abs, ascending=False)
    stats_df.to_csv(f"Figures/logistic_regression_stats_{class_name.replace('-', '_')}.csv",
                    index=False, encoding='utf-8-sig') # для красоты сохраним
    
    print(f"Всего признаков: {len(stats_df)}")
    print(f"Значимых признаков (p < 0.05 и 0 не в ДИ): {stats_df['значимый'].sum()}")
    print(f"\nТоп-10 значимых признаков:")
    print(stats_df[stats_df["значимый"]].head(10).round(4).to_string(index=False))
    
    all_stats.append(stats_df)


# Оставим только значимое
# Признак значим, если он значим хотя бы для одного класса
significant_features = set()
for stats_df in all_stats:
    sig = stats_df[stats_df["значимый"]]["признак"].tolist()
    significant_features.update(sig)
significant_features = list(significant_features)
print(f"Всего уникальных значимых признаков: {len(significant_features)}")

# Сохраняем значимые признаки с названиями белков и статистикой
significant_df = og_info.loc[significant_features, 
                              ["product", "product_kind", "n_genomes_detected"]].copy()
significant_df.index.name = "ортологическая группа"
significant_df = significant_df.reset_index()

# Добавляем информацию о том, для каких классов признак значим
for stats_df in all_stats:
    class_name = stats_df["признак"].iloc[0] if "признак" in stats_df.columns else "unknown"
    # Находим класс по имени файла, но проще — проходим по all_stats
    pass

# Более простой способ: добавляем столбцы с коэффициентами из каждого класса
for i, stats_df in enumerate(all_stats):
    class_name = classes[i]
    # Словарь {признак: коэффициент} для этого класса
    coef_dict = dict(zip(stats_df["признак"], stats_df["коэффициент"]))
    pval_dict = dict(zip(stats_df["признак"], stats_df["p-значение"]))
    significant_df[f"коэффициент_{class_name}"] = significant_df["ортологическая группа"].map(coef_dict)
    significant_df[f"p-значение_{class_name}"] = significant_df["ортологическая группа"].map(pval_dict)

# Сортируем по среднему абсолютному коэффициенту
coef_cols = [c for c in significant_df.columns if c.startswith("коэффициент_")]
significant_df["средний |коэффициент|"] = significant_df[coef_cols].abs().mean(axis=1)
significant_df = significant_df.sort_values("средний |коэффициент|", ascending=False)

significant_df.to_csv("Figures/significant_features.csv", 
                      index=False, encoding='utf-8-sig')
print(f"Сохранено значимых признаков с названиями: {len(significant_df)}")
print(significant_df.head(10).to_string(index=False))

# 4.7. Изменим названия для сравнения
short = lambda s: (s.str.replace("Symbiont;", "")
                   .str.lower()
                   .str.replace("obligate-", ""))
pred_sym = short(sym["classification"])
sym_metrics = quality(y, pred_sym)




# Перестановочная важность ортологических групп
print("-" * 60)
print("Перестановочная важность ортологических групп")


# Используем значимые признаки, которые отобрали
X_sig = X[significant_features]
# Инициализируем массив важности
importance = pd.Series(0.0, index=significant_features)
splits = list(logo.split(X_sig, y, groups))

for fold_idx, (train, test) in enumerate(splits):
    print(f"  Фолд {fold_idx + 1}/{len(splits)}...")
    X_train, X_test = X_sig.iloc[train], X_sig.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]
    pipe_fold = Pipeline([  #  pipeline для permutation_importance
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=5000, C=best_params["model__C"], random_state=1))
    ])
    pipe_fold.fit(X_train, y_train)
    
    # Вычислюю перестановочную важность на тестовой части
    result = permutation_importance(
        pipe_fold, X_test, y_test,
        scoring="f1_macro", n_repeats=10, random_state=1,
        n_jobs=-1
    )
    
    # Усредняем по фолдам
    importance += result.importances_mean / len(splits)

# 
print("=" * 60)
print("Топ-20 самых важных ортологических групп")
top_20 = importance.nlargest(20).index
show = og_info.loc[top_20, ["product", "product_kind", "n_genomes_detected"]].copy()
show["importance"] = importance.loc[top_20]
show = show.sort_values("importance", ascending=False)
print(show.round(3).to_string())

# постройте тепловую карту «ортологическая группа × образ жизни»
print("\n" + "-" * 60)
print("Тепловая карта: ортогруппа × образ жизни")
# Доля геномов каждого класса, у которых группа обнаружена
share = present[top_20].groupby(y).mean().T
fig, ax = plt.subplots(figsize=(8, 10))
im = ax.imshow(share, aspect="auto", cmap="viridis", vmin=0, vmax=1)
names = og_info.loc[top_20, "product"]
ax.set_yticks(range(20))
ax.set_yticklabels(names, fontsize=7)
ax.set_xticks(range(3))
ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=9)

# Цветовая шкала
cbar = plt.colorbar(im, ax=ax, label="доля геномов с обнаруженной ОГ")

ax.set_title("Топ-20 важных ортологических групп\n(доля геномов с обнаруженной группой)")
plt.tight_layout()
plt.savefig("Figures/heatmap_top_20_groups.png", dpi=300, bbox_inches="tight")


# Сравнениее с предсказанием просто по статистике генома
print("\n" + "-" * 60)
print("Сравнение с базовой моделью на статистике генома")
G = np.log10(stats[["genome_size", "n_proteins", "n_og_detected"]])
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
base_score = cross_val_score(base, G, y, cv=logo, groups=groups,
                             scoring="f1_macro").mean().round(3)

print(f"macro-F1 на статистике генома (длина, число белков, число ОГ): {base_score}")
print(f"macro-F1 на ортологических группах: {metrics_values[2]}")
print(f"\nРазница: {metrics_values[2] - base_score}")
print(f"Значимых признаков: {len(significant_features)}")




### 4.9 Биологическая интерпретация результатов 
# Характерные для разных групп:

print("\n  1. Характерные для свободноживущих (утрачены симбионтами):")
free_living_specific = share[(share["free-living"] > 0.5) & 
                              (share["host-associated"] < 0.5) & 
                              (share["intracellular"] < 0.5)]
print(f"     Найдено групп: {len(free_living_specific)}")
if len(free_living_specific) > 0:
    print(f"     Примеры:")
    for og_id in free_living_specific.index[:5]:
        product = og_info.loc[og_id, 'product']
        detected = og_info.loc[og_id, 'n_genomes_detected']
        print(f"       - {product} (обнаружена в {detected} геномах)")

print("\n  2. Характерные для симбионтов (host-associated или intracellular):")
symbiont_specific = share[(share["free-living"] < 0.5) & 
                           ((share["host-associated"] > 0.3) | 
                            (share["intracellular"] > 0.3))]
print(f"     Найдено групп: {len(symbiont_specific)}")
if len(symbiont_specific) > 0:
    print(f"     Примеры:")
    for og_id in symbiont_specific.index[:5]:
        product = og_info.loc[og_id, 'product']
        detected = og_info.loc[og_id, 'n_genomes_detected']
        print(f"       - {product} (обнаружена в {detected} геномах)")

print("\n  3. Маркеры внутриклеточных симбионтов:")
intracellular_specific = share[(share["intracellular"] > 0.5) & 
                                (share["free-living"] < 0.5)]
print(f"     Найдено групп: {len(intracellular_specific)}")
if len(intracellular_specific) > 0:
    print(f"     Примеры:")
    for og_id in intracellular_specific.index[:5]:
        product = og_info.loc[og_id, 'product']
        detected = og_info.loc[og_id, 'n_genomes_detected']
        print(f"       - {product} (обнаружена в {detected} геномах)")

print("\n  4. Универсальные (есть у всех классов):")
universal = share[(share["free-living"] > 0.3) & 
                   (share["host-associated"] > 0.3) & 
                   (share["intracellular"] > 0.3)]
print(f"     Найдено групп: {len(universal)}")
if len(universal) > 0:
    print(f"     Примеры:")
    for og_id in universal.index[:5]:
        product = og_info.loc[og_id, 'product']
        detected = og_info.loc[og_id, 'n_genomes_detected']
        print(f"       - {product} (обнаружена в {detected} геномах)")



print("Сравнение с коэффициентами логистической регрессии")

# значимые признаки из логистической регрессии
lr_stats_files = [
    "Figures/logistic_regression_stats_free_living.csv",
    "Figures/logistic_regression_stats_host_associated.csv",
    "Figures/logistic_regression_stats_intracellular.csv"
]

lr_significant = set()
for file in lr_stats_files:
    if os.path.exists(file):
        df = pd.read_csv(file)
        sig = df[df["значимый"] == True]["признак"].tolist()
        lr_significant.update(sig)
lr_significant = list(lr_significant)

#  пересечение с перестановочной важностью
overlap_lr = set(top_20) & set(lr_significant)
print(f"Пересечение топ-20 (перестановочная важность) и значимых (логистическая регрессия): {len(overlap_lr)}")

if len(overlap_lr) > 0:
    print("\nГруппы, которые важны для обеих моделей:")
    for og_id in list(overlap_lr)[:10]:
        product = og_info.loc[og_id, 'product']
        imp = importance.loc[og_id]
        print(f"  - {product} (важность: {imp:.3f})")
else:
    print("\nПересечения нет — модели используют разные признаки")



"""
Топ-20 важных групп по случайному лесу
============================================================
                                                                             product product_kind  n_genomes_detected  importance
OG0006956                          winged helix-turn-helix domain-containing protein    annotated                 145      0.0208
OG0002349                                radical SAM/SPASM domain-containing protein    annotated                 163      0.0125
OG0015715                                          DUF2087 domain-containing protein    annotated                 100      0.0124
OG0008197                                            cupin domain-containing protein    annotated                 104      0.0124
OG0008687                                 formylmethanofuran dehydrogenase subunit C    annotated                 117      0.0122
OG0001454                                                       ammonium transporter    annotated                 127      0.0119
OG0000128                                             phosphoglycerate dehydrogenase    annotated                 195      0.0113
OG0005170                  arsenosugar biosynthesis radical SAM (seleno)protein ArsS    annotated                 176      0.0110
OG0000252                                      carbohydrate ABC transporter permease    annotated                 216      0.0108
OG0000782                                                    DNA repair protein RecN    annotated                 216      0.0103
OG0004486                                 helix-turn-helix domain-containing protein    annotated                 155      0.0103
OG0012167  bifunctional phosphoserine phosphatase/homoserine phosphotransferase ThrH    annotated                 133      0.0102
OG0001358                                                     (Fe-S)-binding protein    annotated                 209      0.0096
OG0001245                                                    thymidine phosphorylase    annotated                 175      0.0096
OG0000499                                   carbon-nitrogen hydrolase family protein    annotated                 198      0.0092
OG0000689                                                      GTP 3',8-cyclase MoaA    annotated                 218      0.0091
OG0000183                                      ArsR/SmtB family transcription factor    annotated                 168      0.0089
OG0002301                                             TOBE domain-containing protein    annotated                 110      0.0085
OG0001717              protein-methionine-sulfoxide reductase catalytic subunit MsrP    annotated                  92      0.0084
OG0001431                                      molybdopterin molybdotransferase MoeA    annotated                 143      0.0079
"""


"""
Топ-20 самых важных ортологических групп
                                                                           product product_kind  n_genomes_detected  importance
OG0007620                               helix-turn-helix domain-containing protein    annotated                  23       0.013
OG0000465                          tol-pal system-associated acyl-CoA thioesterase    annotated                 166       0.012
OG0003606                                                      DnaD family protein    annotated                  45       0.012
OG0008186  prepilin-type N-terminal cleavage/methylation domain-containing protein    annotated                 105       0.011
OG0003095                                                       response regulator    annotated                 199       0.010
OG0005968                                         HD-GYP domain-containing protein    annotated                 136       0.010
OG0018662                                                         sulfotransferase    annotated                  51       0.010
OG0001586                                                       RNase adapter RapZ    annotated                  88       0.010
OG0004617                                                   DMT family transporter    annotated                 147       0.010
OG0009960                                      alpha/beta hydrolase family protein    annotated                 126       0.010
OG0000897                                                 cation:proton antiporter    annotated                 186       0.009
OG0003617                                            LPS assembly lipoprotein LptE    annotated                  62       0.009
OG0002199                                      homoserine O-acetyltransferase MetX    annotated                 177       0.009
OG0005878                                                  site-specific integrase    annotated                 187       0.009
OG0000569                                                   DMT family transporter    annotated                 191       0.009
OG0012946                                                       response regulator    annotated                 191       0.008
OG0016604                                                                      NaN         none                  96       0.008
OG0009769                                                   DMT family transporter    annotated                 185       0.008
OG0000830                                         tetratricopeptide repeat protein    annotated                 195       0.008
OG0000826                                        DUF2608 domain-containing protein    annotated                  33       0.008
"""