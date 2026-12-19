# Файлы из гитхаба загружаются, вам ничего скачивать не надо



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
 
low = stats["completeness_uni56"] < 80
print(pd.concat([stats["completeness_uni56"],
                 stats["n_contigs"]], axis=1)[low])
