# 4.1. Загрузка данных и разведочный анализ (этап 1)
# Файлы из гитхаба загружаются, вам ничего скачивать не надо
# У вас должна быть папка Figures или запускайте в гитхабе


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
 


genomes = pd.read_csv("https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/genomes.tsv", sep="\t",
                      index_col="genome")
stats = pd.read_csv("https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/genome_stats.tsv", sep="\t",
                    index_col="genome")
bits = pd.read_csv("https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/og_bitscores.tsv", sep="\t",
                   index_col=0)
sym = pd.read_csv("https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/symclatron.tsv", sep="\t",
                  index_col=0)
prov = pd.read_csv("https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/label_provenance.tsv",
                   sep="\t", index_col=0)
og_info = pd.read_csv("https://raw.githubusercontent.com/Lemonchif/Project_ML_symclatron/refs/heads/main/og_info.tsv", sep="\t",
                      index_col=0)
 
assert len(genomes) == bits.shape[0] == 250
assert (bits.index == genomes.index).all()
assert (sym.index == genomes.index).all()

# все таблицы содержат одни и те же 250 геномов в одном порядке, а в матрице 1000 столбцов
print("Список столбцов:", genomes.columns.tolist())
print(genomes["lifestyle"].value_counts()) # число геномов каждого образа жизни
"""
free-living        107
host-associated     77
intracellular       66
"""

classes = ["free-living", "host-associated",
           "intracellular"]
y = genomes["lifestyle"]
groups = genomes["genus"]
# Таблица  «группа хозяев × образ жизни» 
print(pd.crosstab(genomes["host_group"], y))
"""
lifestyle            free-living  host-associated  intracellular
host_group                                                      
freshwater alga                0                2              0
fungus                         0                1              0
insect                         0                9             30
marine invertebrate            3               16              0
marine microalga               4                3              0
none                          95                0              0
other invertebrate             0                2              2
plant                          5                6              0
prokaryote                     0                1              0
protist                        0                7             10
vertebrate                     0               30             24
"""

print(genomes["phylum"].value_counts().head(8))
"""
Pseudomonadota       131
Mycoplasmatota        20
Cyanobacteriota       20
Chlamydiota           13
Actinomycetota         9
Bacteroidota           8
Methanobacteriota      6
Bacillota              6
"""

print(genomes["genus"].value_counts().head(12))

"""
Chlamydia         7
Rickettsia        7
Legionella        6
Wolbachia         6
Buchnera          5
Synechococcus     4
Endozoicomonas    4
Francisella       4
Spiroplasma       4
Anaplasma         3
Bartonella        3
Bordetella        3
"""

print(genomes["habitat"].value_counts())

"""
host           110
marine          54
soil            49
freshwater      19
thermal         17
hypersaline      1
"""

# геномы разных классов по статистике сборок
cols = ["genome_size", "gc_percent", "n_proteins",
        "n_og_detected", "completeness_uni56"]
table = stats[cols].copy()
table["genome_size"] = np.log10(table["genome_size"])


fig, axes = plt.subplots(1, 5, figsize=(13, 3))
for ax, col in zip(axes, cols):
    ax.boxplot([table.loc[y == c, col] for c in classes])
    ax.set_title(col, fontsize=9)
    ax.set_xticklabels(classes, rotation=30, ha="right",
                       fontsize=8)
plt.tight_layout()
plt.savefig("Figures/genome_stats_boxplot.png", dpi=300, bbox_inches="tight") # число геномов по типам, родам и средам обитания.



print("доля нулей: %.2f" % (bits == 0).to_numpy().mean())
print(bits.stack().describe().round(1))


"""
доля нулей: 0.58
count    250000.0
mean         40.3
std         110.0
min           0.0
25%           0.0
50%           0.0
75%          24.1
max        6106.1
"""
 
low = stats["completeness_uni56"] < 80
print(pd.concat([stats["completeness_uni56"],
                 stats["n_contigs"]], axis=1)[low])

"""
их признаки ненадёжны — часть ортологических групп не найдена просто потому, что геном не собран полностью
                 completeness_uni56  n_contigs
genome                                        
GCF_000441575.1               39.29          1
GCF_000021505.1               48.21          1
GCF_000442605.1               50.00          1
GCA_016191645.1               76.79        271
GCF_000017525.1               67.86          1
GCF_000022945.1               75.00          1
GCF_000219195.1               53.57          1
GCF_000147015.1               69.64          1
GCF_000008085.1               75.00          1

стоит следить, где они оказываются на картах PCA и UMAP, в кластерах и в списках ошибок.
"""



# 4.2: Подготовка признаков

# Целевая переменная (образ жизни) и группы для кросс-валидации (род)
y = genomes["lifestyle"]
groups = genomes["genus"]
present = bits >= 20

# Шаг 2: Находим ортогруппы (столбцы), которые присутствуют хотя бы в 10 геномах
# present.sum(axis=0) считает количество True (т.е. геномов с битскором >= 20) для каждого столбца

# Шаг 3: Фильтруем матрицу bits, оставляя только нужные столбцы, 
# и применяем логарифмическое преобразование log(1 + x) для сглаживания разброса
# ортогруппы, найденные хотя бы в 10 геномах
X = np.log1p(bits.loc[:, present.sum(axis=0) >= 10])
print(X.shape)


print(f"Исходное количество признаков (ортогрупп): {bits.shape[1]}")
print(f"Количество признаков после фильтрации (найдены >= 10 раз): {X.shape[1]}")
print(f"Размерность итоговой матрицы признаков X: {X.shape} (объекты × признаки)")
print("\nПервые 5 строк и 5 столбцов матрицы признаков X (log1p bitscores):")
print(X.iloc[:5, :5].round(2))


"""
Исходное количество признаков (ортогрупп): 1000
Количество признаков после фильтрации (найдены >= 10 раз): 825
Размерность итоговой матрицы признаков X: (250, 825) (объекты × признаки)


Первые 5 строк и 5 столбцов матрицы признаков X (log1p bitscores):
                 OG0000023  OG0000033  OG0000035  OG0000037  OG0000042
genome                                                                
GCF_000018785.1       4.49       4.30       4.55       3.62       0.00
GCF_000953195.1       4.32       4.29       4.60       3.13       0.00
GCF_000221025.1       6.01       5.23       4.87       4.97       4.94
GCF_000021485.1       5.98       5.21       4.84       4.83       4.90
GCF_000022565.1       5.96       4.88       4.69       5.34       4.93
"""