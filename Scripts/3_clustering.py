# 4.3: Снижение размерности и кластеризация геномов

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (adjusted_rand_score,
                             normalized_mutual_info_score,
                             silhouette_score)
import umap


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

# 2. ПОДГОТОВКА ПРИЗНАКОВ (как в п. 4.2)
classes = ["free-living", "host-associated", "intracellular"]
y = genomes["lifestyle"]
groups = genomes["genus"]
cols = ["genome_size", "gc_percent", "n_proteins",
        "n_og_detected", "completeness_uni56"]

present = bits >= 20 # ортогруппа обнаружена в геноме
X = np.log1p(bits.loc[:, present.sum(axis=0) >= 10]) # ортогруппы, найденные хотя бы в 10 геномах
Xs = StandardScaler().fit_transform(X)

print(f"Размерность X: {X.shape}, после масштабирования: {Xs.shape}\n")

# Вспомогательная функция для scatter-графиков
def scatter(points, labels, ax):
    for i, label in enumerate(labels.value_counts().index):
        sel = (labels == label).to_numpy()
        ax.scatter(points[sel, 0], points[sel, 1], s=40,
                   color=plt.cm.tab10(i), label=label)
    ax.legend(fontsize=8)

# 
# 3. PCA
print("-" * 60)
print("PCA: снижение размерности")

pca = PCA(n_components=20).fit(Xs) # 20 компонент
var = pca.explained_variance_ratio_ * 100 # доля общей дисперсии матрицы Xs, которую объясняет каждая компонента
print("объяснённая дисперсия, %:", var[:5].round(1))
# объяснённая дисперсия, %: [27.6  4.7  3.5  3.1  2.4]
pcs = pca.transform(Xs)

# PCA по образу жизни
fig, ax = plt.subplots(figsize=(7, 5))
scatter(pcs, y, ax)
ax.set(xlabel=f"PC1, {var[0]:.1f} %", ylabel=f"PC2, {var[1]:.1f} %", title="PCA: геномы по образу жизни")
plt.tight_layout()
plt.savefig("Figures/pca_lifestyle.png", dpi=300, bbox_inches="tight")


# PCA по типам (филумам) бактерий (6 самых крупных + "другие")
top = genomes["phylum"].value_counts().index[:6]
phylum = genomes["phylum"].where(genomes["phylum"].isin(top), "другие") # шесть самых крупных типов, остальные объединены
fig, ax = plt.subplots(figsize=(7, 5))
scatter(pcs, phylum, ax)
ax.set(xlabel=f"PC1, {var[0]:.1f} %", ylabel=f"PC2, {var[1]:.1f} %",
       title="PCA: геномы по типам")
plt.tight_layout()
plt.savefig("Figures/pca_phylum.png", dpi=300, bbox_inches="tight")

# с чем связана первая компонента — с образом жизни или с размером генома:
# Корреляция Спирмена между PC и статистикой сборок
print("\nКорреляция Спирмена между компонентами PCA и статистикой:")
for col in cols:
    print("%-16s PC1: %+.2f   PC2: %+.2f" % (
        col, spearmanr(pcs[:, 0], stats[col])[0],
        spearmanr(pcs[:, 1], stats[col])[0]))

"""
Корреляция Спирмена между компонентами PCA и статистикой:
genome_size      PC1: +0.96   PC2: +0.02
gc_percent       PC1: +0.74   PC2: -0.00
n_proteins       PC1: +0.97   PC2: -0.03
n_og_detected    PC1: +1.00   PC2: +0.05
completeness_uni56 PC1: +0.65   PC2: +0.23
"""


# 4. UMAP
print("\n" + "-" * 60)
print("UMAP: снижение размерности")
emb = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=1).fit_transform(Xs)
fig, ax = plt.subplots(figsize=(7, 5))
scatter(emb, y, ax)
ax.set(xlabel="UMAP 1", ylabel="UMAP 2", title="UMAP: геномы по образу жизни")
plt.tight_layout()
plt.savefig("Figures/umap_lifestyle.png", dpi=300, bbox_inches="tight")

print("\n" + "-" * 60)
print("UMAP: снижение размерности")
emb = umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=1).fit_transform(Xs)
fig, ax = plt.subplots(figsize=(7, 5))
scatter(emb, phylum, ax)
ax.set(xlabel="UMAP 1", ylabel="UMAP 2", title="UMAP: геномы по филумам")
plt.tight_layout()
plt.savefig("Figures/umap_phylum.png", dpi=300, bbox_inches="tight")


# 5. Кластеризация
# 1. агломеративной кластеризацией с linkage='ward' / Дендрограмма
print("\n" + "-" * 60)
print("Иерархическая кластеризация (Ward)")

Z = linkage(Xs, method="ward")
fig, ax = plt.subplots(figsize=(12, 4))
order = dendrogram(Z, no_labels=True, ax=ax)["leaves"]
rank = {c: i for i, c in enumerate(y.value_counts().index)}
low = -0.06 * Z[:, 2].max()
ax.scatter(order, np.full(len(order), low), marker="s",
           s=30, c=[plt.cm.tab10(rank[c]) for c in y.iloc[order]])
ax.set_ylim(low * 2, Z[:, 2].max() * 1.02)
ax.set_ylabel("расстояние Уорда")
ax.set_title("Дендрограмма геномов (раскраска по образу жизни)")
plt.tight_layout()
plt.savefig("Figures/dendrogram.png", dpi=300, bbox_inches="tight")

# Разрезание дендрограммы на 3 кластера
lab_ward = fcluster(Z, 3, criterion="maxclust")
print("\nТаблица сопряжённости: образ жизни × кластеры дендрограммы (k=3)")
print(pd.crosstab(y, lab_ward))
"""
Таблица сопряжённости: образ жизни × кластеры дендрограммы (k=3)
col_0             1   2   3
lifestyle                  
free-living      87  20   0
host-associated  27  15  35
intracellular     2  16  48

"""
warD = pd.crosstab(y, lab_ward)
warD.to_csv("Figures/warD_lifestyle_crosstab.csv", encoding="utf-8-sig")

from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, adjusted_mutual_info_score

# Полный филум (все типы, как в genomes)
phylum_full = genomes["phylum"]
# 6 крупнейших + "другие" (та же логика, что для PCA)
top = genomes["phylum"].value_counts().index[:6]
phylum_top = genomes["phylum"].where(genomes["phylum"].isin(top), "другие")

print("\nСопряжённость кластеров Ward (k=3) с филумом (6+другие)")
print(pd.crosstab(phylum_top, lab_ward).to_string())

print("\nМетрики согласия Ward (k=3):")
for name, target in [("lifestyle", y),
                     ("phylum (полный)", phylum_full),
                     ("phylum (6+др.)", phylum_top)]:
    print("%-18s ARI=%.3f  NMI=%.3f  AMI=%.3f" % (
        name,
        adjusted_rand_score(target, lab_ward),
        normalized_mutual_info_score(target, lab_ward),
        adjusted_mutual_info_score(target, lab_ward)))

"""
Сопряжённость кластеров Ward (k=3) с филумом (6+другие)
col_0             1   2   3
phylum                     
Actinomycetota    9   0   0
Bacteroidota      1   0   7
Chlamydiota       0  13   0
Cyanobacteriota   8  12   0
Mycoplasmatota    0   2  18
Pseudomonadota   66  13  52
другие           32  11   6

Метрики согласия Ward (k=3):
lifestyle          ARI=0.325  NMI=0.319  AMI=0.314
phylum (полный)    ARI=0.097  NMI=0.298  AMI=0.243
phylum (6+др.)     ARI=0.110  NMI=0.233  AMI=0.217
"""


# 2. KMeans: перебор числа кластеров
# KMeans при k от 2 до 10
print("\n" + "-" * 60)
print("KMeans: перебор k от 2 до 10")
rows = []
for k in range(2, 11):
    lab = KMeans(n_clusters=k, n_init=10,
                 random_state=1).fit_predict(Xs)
    rows.append([k,
                 adjusted_rand_score(y, lab), # скорректированный индекс Рэнда (ARI) 
                 normalized_mutual_info_score(y, lab), # нормализованную взаимную информацию (NMI) 
                 adjusted_rand_score(phylum, lab), # ARI относительно типа 
                 silhouette_score(Xs, lab)]) # силуэтный коэффициент

df_kmeans = pd.DataFrame(rows, columns=[
    "k", "ARI образ жизни", "NMI образ жизни",
    "ARI тип", "силуэт"])
print(df_kmeans.round(3).to_string(index=False))

"""
KMeans: перебор k от 2 до 10
 k  ARI образ жизни  NMI образ жизни  ARI тип  силуэт
 2            0.321            0.287    0.036   0.188
 3            0.280            0.310    0.067   0.107
 4            0.180            0.268    0.183   0.095
 5            0.189            0.282    0.282   0.082
 6            0.169            0.282    0.166   0.087
 7            0.165            0.292    0.119   0.095
 8            0.213            0.346    0.205   0.093
 9            0.148            0.311    0.221   0.118
10            0.165            0.328    0.116   0.109
"""

# График метрик KMeans
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(df_kmeans["k"], df_kmeans["ARI образ жизни"],
        "o-", label="ARI (образ жизни)")
ax.plot(df_kmeans["k"], df_kmeans["NMI образ жизни"],
        "s-", label="NMI (образ жизни)")
ax.plot(df_kmeans["k"], df_kmeans["ARI тип"],
        "^-", label="ARI (тип)")
ax.plot(df_kmeans["k"], df_kmeans["силуэт"],
        "D-", label="силуэт")
ax.set(xlabel="число кластеров k", ylabel="значение метрики",
       title="KMeans: метрики качества")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Figures/kmeans_metrics.png", dpi=300, bbox_inches="tight")


# 3. DBSCAN
print("\n" + "-" * 60)
print("DBSCAN: подбор параметра eps")
# График расстояний до 10-го соседа
d = NearestNeighbors(n_neighbors=10).fit(Xs).kneighbors(Xs)[0]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.sort(d[:, -1]))
ax.set_ylabel("расстояние до 10-го соседа")
ax.set_xlabel("индекс точки (отсортировано)")
ax.set_title("K-расстояний график для подбора eps")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("Figures/dbscan_kdist.png", dpi=300, bbox_inches="tight")


# Подбираем eps по графику (значение в районе излома). точка — core, если в радиусе eps у неё ≥ min_samples соседей; core-точки соединяются в кластеры
eps = 28  # подобрала по графику
lab_db = DBSCAN(eps=eps, min_samples=5).fit_predict(Xs) # 28

print(f"\nDBSCAN (eps={eps}, min_samples=5):")
print(f"Число кластеров: {len(set(lab_db)) - (1 if -1 in lab_db else 0)}")
print(f"Доля точек, отнесённых к шуму (-1): {(lab_db == -1).mean():.2%}")
print("\nТаблица сопряжённости: образ жизни × кластеры DBSCAN")
print(pd.crosstab(y, lab_db))
ct = pd.crosstab(y, lab_db)
ct.to_csv("Figures/dbscan_lifestyle_crosstab.csv", encoding="utf-8-sig")
"""
DBSCAN (eps=28, min_samples=5):
Число кластеров: 3
Доля точек, отнесённых к шуму (-1): 52.40%

Таблица сопряжённости: образ жизни × кластеры DBSCAN
col_0            -1   0   1   2
lifestyle                      
free-living      92  15   0   0
host-associated  31  39   7   0
intracellular     8  52   0   6

"""

# 9 геномов с полнотой < 80 %
low_idx = stats.index[stats["completeness_uni56"] < 80]

# их кластеры в DBSCAN (eps=32.25)
print("Геномы с completeness_uni56 < 80 и их кластеры DBSCAN:")
print(pd.concat([
    stats.loc[low_idx, ["completeness_uni56", "n_contigs"]],
    genomes.loc[low_idx, ["lifestyle", "phylum", "genus"]],
    pd.Series(lab_db, index=genomes.index, name="dbscan_cluster").loc[low_idx]
], axis=1))