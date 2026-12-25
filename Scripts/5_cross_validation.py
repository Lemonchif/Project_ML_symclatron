# Этап 4.5: Перекрёстная проверка с учётом родства геномов

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold, StratifiedKFold, cross_val_score, cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay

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

# Сравнение 2 схем перекрёстной проверки: роды с тесте и обучении одинаковы и нет
print("\nСравнение схем перекрёстной проверки")
# Создаём конвейер: масштабирование → отбор 200 признаков → логистическая регрессия
select = SelectKBest(f_classif, k=200)

# нельзя оценивать качество модели на тех же данных, на котых она обучалась
clf = make_pipeline(StandardScaler(), select, LogisticRegression(max_iter=5000))  # масштабирование и отбор 200 признаков внутри пайплайна => на каждом фолде scaler и SelectKBest обучаются только на train-части
#
logo = GroupKFold(n_splits=5) # одна группа - один род. 5 фолдов. Тест состоит только из родов, которых модель не видела при обучении. 
strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=1) # Стратифицированная схема: перемешивает все геномы, сохраняя баланс классов
by_genus = cross_val_score(clf, X, y, cv=logo, groups=groups,
                           scoring="f1_macro") # оценка по групповой схеме (с учётом родства)
by_strat = cross_val_score(clf, X, y, scoring="f1_macro",
                           cv=strat) # оценка по стратифицированной схеме (без учёта родства)
# я не возилась с коэфициэнтами и их значимостью, так как не в этом задача и предсказание в любом случае так-себе
print("\nРезультаты перекрёстной проверки (macro-F1):")
print("По родам (GroupKFold):           %.3f ± %.3f" % (by_genus.mean(), by_genus.std()))
print("Стратифицированная (Stratified): %.3f ± %.3f" % (by_strat.mean(), by_strat.std())) 
print("\nРазница: %.3f" % (by_strat.mean() - by_genus.mean()))

cv_results = pd.DataFrame({
    "схема": ["GroupKFold (по родам)", "StratifiedKFold"],
    "macro-F1 mean": [by_genus.mean(), by_strat.mean()],
    "macro-F1 std":  [by_genus.std(),  by_strat.std()],
    "разница с GroupKFold": [0.0, by_strat.mean() - by_genus.mean()],
})
cv_results.to_csv("Figures/cv_schemes_comparison.csv",
                  index=False, encoding="utf-8-sig")


"""
Результаты перекрёстной проверки (macro-F1):
По родам (GroupKFold):                  0.792 ± 0.027
Стратифицированная (Stratified): 0.861 ± 0.051
Разница: 0.069      
"""


# Ошибки. Анализ
print("-" * 60)
print("\nАнализ ошибок групповой схемы")
pred_by_genus = cross_val_predict(clf, X, y, cv=logo, groups=groups) #  предсказания групповой перекрёстной проверки
errors_df = pd.DataFrame({
    "образ жизни": y,
    "предсказание": pred_by_genus,
    "ошибка": pred_by_genus != y,
    "род": groups,
    "тип": genomes["phylum"]
})

print("\nОшибки по типам (phylum):")
errors_by_phylum = errors_df.groupby("тип")["ошибка"].agg(["sum", "size", "mean"])
errors_by_phylum.columns = ["число ошибок", "всего геномов", "доля ошибок"]
errors_by_phylum = errors_by_phylum.sort_values("доля ошибок", ascending=False)
print(errors_by_phylum.to_string())

"""
Ошибки по типам (phylum):
                            число ошибок  всего геномов  доля ошибок
тип                                                                 
Candidatus Tectimicrobiota             2              2     1.000000
Nanobdellota                           1              1     1.000000
Nitrososphaerota                       1              3     0.333333
Pseudomonadota                        39            131     0.297710
Cyanobacteriota                        2             20     0.100000
Mycoplasmatota                         2             20     0.100000
Chlamydiota                            1             13     0.076923
Actinomycetota                         0              9     0.000000
Acidobacteriota                        0              2     0.000000
Chlorobiota                            0              1     0.000000
Campylobacterota                       0              2     0.000000
Bacillota                              0              6     0.000000
Bacteroidota                           0              8     0.000000
Aquificota                             0              2     0.000000
Methanobacteriota                      0              6     0.000000
Chloroflexota                          0              2     0.000000
Deinococcota                           0              3     0.000000
Myxococcota                            0              1     0.000000
Nitrospirota                           0              1     0.000000
Planctomycetota                        0              2     0.000000
Spirochaetota                          0              4     0.000000
Thermodesulfobacteriota                0              4     0.000000
Thermoproteota                         0              2     0.000000
Thermotogota                           0              2     0.000000
Verrucomicrobiota                      0              3     0.000000
"""
#  анализ проблемных родов
print("\n\nОшибки по родам:")
errors_by_genus = errors_df.groupby("род")["ошибка"].agg(["sum", "size"])
errors_by_genus.columns = ["число ошибок", "всего геномов"]
errors_by_genus = errors_by_genus[errors_by_genus["число ошибок"] > 0]
errors_by_genus = errors_by_genus.sort_values("число ошибок", ascending=False)
print(errors_by_genus.to_string())

assoc_by_genus = (
    genomes.loc[errors_df.index, "association"]
    .fillna("—")
    .groupby(errors_df["род"])
    .agg(lambda s: "; ".join(sorted(set(s)))) # уникальные association внутри каждого рода (через ;)
)

errors_by_genus = errors_by_genus.join(assoc_by_genus.rename("association"))
print("\nОшибки по родам (с описанием связи с хозяином):")
print(errors_by_genus.to_string())

errors_by_genus.to_csv("Figures/cv_errors_by_genus.csv",
                       encoding="utf-8-sig")


"""
Ошибки по родам:
                                число ошибок  всего геномов
род                                                        
Endozoicomonas                             3              4
Acholeplasma                               2              2
Liberibacter                               2              2
Arsenophonus                               2              2
Bordetella                                 2              3
Bartonella                                 2              3
Candidatus Endolissoclinum                 2              2
Candidatus Entotheonella                   2              2
Candidatus Thiosymbion                     2              2
Brucella                                   2              2
Teredinibacter                             2              2
Legionella                                 2              6
Photorhabdus                               2              2
Acidithiobacillus                          1              2
Candidatus Cenarchaeum                     1              1
Candidatus Endoriftia                      1              1
Candidatus Atelocyanobacterium             1              2
Aliivibrio                                 1              1
Candidatus Stammera                        1              1
Candidatus Ruthturnera                     1              1
Candidatus Riesia                          1              1
Candidatus Phycosocius                     1              2
Candidatus Pelagibacter                    1              1
Candidatus Ishikawella                     1              1
Chlamydia                                  1              7
Candidatus Tectiglobus                     1              1
Idiomarina                                 1              1
Gilliamella                                1              1
Candidatus Williamhamiltonella             1              1
Nanoarchaeum                               1              1
Oceanicaulis                               1              1
Nitrosococcus                              1              1
Prochloron                                 1              1
Wolbachia                                  1              6
"""

# Проверка, может, это большие геномы
problem_genera = errors_by_genus.index.tolist()  # все роды с ошибками

# длину генома в лог-шкале (как в разведочном анализе)
gs = np.log10(stats["genome_size"])
fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(problem_genera)), 4))
data = [gs[errors_df["род"] == g] for g in problem_genera]
ax.boxplot(data, labels=problem_genera, vert=True)
ax.set_ylabel("log10(genome_size, п.н.)")
ax.set_title("Размер генома у родов, где GroupKFold ошибается")
ax.tick_params(axis="x", rotation=45, labelsize=8)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
# plt.savefig("Figures/genome_size_problem_genera.png", dpi=300, bbox_inches="tight")
# вроде да, а вроде нет.