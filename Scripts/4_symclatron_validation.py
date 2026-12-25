# Этап 4.4: Проверка предсказаний symclatron

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import spearmanr
from sklearn.metrics import (ConfusionMatrixDisplay,
                             accuracy_score,
                             balanced_accuracy_score,
                             f1_score)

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
print("Приведение классов symclatron к меткам набора")

# Функция для преобразования названий классов. Чтобы проверить литературу и симклатрон
short = lambda s: (s.str.replace("Symbiont;", "")
                   .str.lower()
                   .str.replace("obligate-", "")) 

# Предсказания без порога и с порогом уверенности
pred_sym = short(sym["classification"])
pred_thr = short(sym["classification_thresholded"])
print("Уникальные классы без порога:", pred_sym.unique())
print("Уникальные классы с порогом:", pred_thr.unique())
print()

# Метрики качества
print("\nМетрики качества symclatron")
def quality(true, pred):
    f1 = f1_score(true, pred, average="macro", labels=classes)
    return [accuracy_score(true, pred),
            balanced_accuracy_score(true, pred), f1]
metrics = ["accuracy", "balanced accuracy", "macro-F1"]
results_df = pd.DataFrame({
    "без порога": quality(y, pred_sym),
    "с порогом": quality(y, pred_thr)
}, index=metrics)
print(results_df.round(3))
print()
results_df.to_csv("Figures/symclatron_QC.csv", encoding="utf-8-sig")

# Матрица ошибок
print("-" * 60)
print("\nМатрица ошибок symclatron (без порога). Смотри сохранённую картинку")
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y, pred_sym,
                                        xticks_rotation=30,
                                        ax=ax)
ax.set_title("Матрица ошибок symclatron (без порога)")
plt.tight_layout()
plt.savefig("Figures/symclatron_confusion_matrix.png", dpi=300, bbox_inches="tight")

# Анализ ошибок (несовпадение с литературой)
print("Геномы, на которых symclatron ошибся (без порога)")
wrong = pred_sym != y
errors_df = pd.DataFrame({
    "образ жизни": y,
    "symclatron": pred_sym,
    "уверенность": sym["confidence"].round(3),
    "полнота, %": stats["completeness_uni56"],
    "метка из": prov["label_source"]
})[wrong].sort_values("уверенность", ascending=False)

print(f"\nВсего ошибок: {wrong.sum()} из {len(y)} ({wrong.mean():.1%})")
print()
print(errors_df)
print()

"""
Геномы, на которых symclatron ошибся (без порога)

Всего ошибок: 10 из 250 (4.0%)

                     образ жизни       symclatron  уверенность  полнота, %    метка из
genome                                                                                
GCF_001007635.1  host-associated      free-living        1.000       98.21  literature
GCF_003112735.1  host-associated      free-living        0.999      100.00  literature
GCF_030158815.1  host-associated      free-living        0.999      100.00  literature
GCF_000586015.1  host-associated      free-living        0.998       85.71  literature
GCF_000252425.1  host-associated      free-living        0.998       94.64  literature
GCF_000015005.1      free-living  host-associated        0.978      100.00  literature
GCA_002914425.1  host-associated      free-living        0.971       89.29  literature
GCF_000522425.1  host-associated      free-living        0.958       94.64  literature
GCA_002688505.1  host-associated    intracellular        0.821       83.93    Table S1
GCF_000183665.1  host-associated    intracellular        0.721       94.64    Table S1
"""

# Непрерывная оценка  symreg_score
print("-" * 60)
print("\nНепрерывная оценка symreg_score")
# номер класса: значения около 0 означают свободноживущий образ жизни, около 2 — облигатный внутриклеточный симбионт. 
fig, ax = plt.subplots(figsize=(4, 3))
ax.boxplot([sym.loc[y == c, "symreg_score"] for c in classes])
ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("symreg_score")
ax.set_title("Распределение symreg_score по классам")
plt.tight_layout()
plt.savefig("Figures/symreg_score_boxplot.png", dpi=300, bbox_inches="tight")

# Корреляция Спирмена между symreg_score и образом жизни кодированным числами 0, 1, 2
rank = y.map(dict(zip(classes, range(3))))  # free-living=0, host-associated=1, intracellular=2
print(f"\nrho Спирмена с образом жизни:{spearmanr(rank, sym["symreg_score"])[0]:.3f}")
print("(0 = free-living, 1 = host-associated, 2 = intracellular)")

print("\nТаксономия и контекст неправильно определённых геномов")
# Метадата ошибочно определённых
compact = pd.DataFrame({
    "organism": genomes.loc[errors_df.index, "organism"],
    "phylum": genomes.loc[errors_df.index, "phylum"],
    "genus": genomes.loc[errors_df.index, "genus"],
    "host_group": genomes.loc[errors_df.index, "host_group"],
    "association":  genomes.loc[errors_df.index, "association"],
    "true": errors_df["образ жизни"],
    "pred": errors_df["symclatron"],
    "conf": errors_df["уверенность"],
    "label_src": prov.loc[errors_df.index, "label_source"],
    "label_note": prov.loc[errors_df.index, "label_note"],
    "s1_label": prov.loc[errors_df.index, "s1_label"]
})
print(compact.to_string()) # тот фрагментированный геном не повлиял, на нём не ошибся.
compact.to_csv("Figures/symclatron_mistakes_why.csv", encoding="utf-8-sig")
"""
                                                      organism                      phylum                     genus           host_group                                                                                                                   association             true             pred   conf   label_src                                                                                  label_note         s1_label
genome                                                                                                                                                                                                                                                                                                                                                                                                                                   
GCF_001007635.1        Candidatus Synechococcus spongiarum 15L             Cyanobacteriota             Synechococcus  marine invertebrate                                                  unicellular cyanobacterial symbiont of marine sponges, living in the mesohyl  host-associated      free-living  1.000  literature                          Table S1 labels it free-living; symbiont of sponges by description      free-living
GCF_003112735.1           Candidatus Phycosocius bacilliformis              Pseudomonadota    Candidatus Phycosocius      freshwater alga                     ectosymbiont living on the surface of the colonial green alga Botryococcus braunii from a freshwater lake  host-associated      free-living  0.999  literature                                                                     symbiont by description              NaN
GCF_030158815.1                Candidatus Phycosocius spiralis              Pseudomonadota    Candidatus Phycosocius      freshwater alga    ectosymbiont living on the surface of the colonial green alga Botryococcus braunii from a freshwater lake (second species)  host-associated      free-living  0.999  literature                                                                     symbiont by description              NaN
GCF_000586015.1        Candidatus Synechococcus spongiarum SH4             Cyanobacteriota             Synechococcus  marine invertebrate                                                        unicellular cyanobacterial symbiont of a marine sponge (second genome)  host-associated      free-living  0.998  literature                          Table S1 labels it free-living; symbiont of sponges by description      free-living
GCF_000252425.1                             Prochloron didemni             Cyanobacteriota                Prochloron  marine invertebrate                                       obligate photosynthetic ectosymbiont in the tunic of didemnid ascidians, not cultivable  host-associated      free-living  0.998  literature  Table S1 labels the genus free-living; by definition of ectosymbiont it is host-associated      free-living
GCF_000015005.1                Mycobacterium smegmatis mc2 155              Actinomycetota             Mycobacterium                 none                                                               free-living soil actinobacterium (fast-growing, non-pathogenic)      free-living  host-associated  0.978  literature                                 Table S1 has two genomes of the genus, both host-associated  host-associated
GCA_002914425.1                 Candidatus Entotheonella serta  Candidatus Tectimicrobiota  Candidatus Entotheonella  marine invertebrate                                                        filamentous symbiont of the sponge Theonella swinhoei (second species)  host-associated      free-living  0.971  literature                                                                     symbiont by description              NaN
GCF_000522425.1                Candidatus Entotheonella factor  Candidatus Tectimicrobiota  Candidatus Entotheonella  marine invertebrate              filamentous symbiont of the sponge Theonella swinhoei, living in the mesohyl and in sponge cells, not cultivable  host-associated      free-living  0.958  literature                                                                     symbiont by description              NaN
GCA_002688505.1                    Candidatus Stammera capleta              Pseudomonadota       Candidatus Stammera               insect                                          gut symbiont of the tortoise beetle Cassida rubiginosa, lives in a specialized organ  host-associated    intracellular  0.821    Table S1                                                          Table S1 labels it host-associated  host-associated
GCF_000183665.1  Candidatus Liberibacter solanacearum CLso-ZC1              Pseudomonadota              Liberibacter                plant  obligate pathogen of solanaceous plants (zebra chip disease), lives in the phloem and in the psyllid vector (second species)  host-associated    intracellular  0.721    Table S1                                                                                         NaN  host-associated
"""

# ой как многог всего( 
# True по литературе в 6 случаях не соответствует классу из статьи симклатрона. 