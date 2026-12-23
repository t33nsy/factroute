import csv

import matplotlib.pyplot as plt
import numpy as np


def read(name):
    return list(csv.DictReader(open(name + ".csv", encoding="utf-8-sig")))


def col(a, k):
    return np.array([float(r[k]) for r in a])


dark = "#183953"
sea = "#007e75"
red = "#b94732"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd4de",
        "text.color": dark,
        "axes.labelcolor": dark,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "font.size": 11,
    }
)


def save(f, name):
    f.tight_layout(pad=1.6)
    f.savefig(name + ".png", dpi=155)
    plt.close(f)


h = read("history")
x = col(h, "epoch")
f, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
for k, l, c in [("loss", "Обучение", dark), ("val_loss", "Валидация", red)]:
    a.plot(x, col(h, k), "o-", label=l, color=c)
a.legend(frameon=False)
a.set_title("Перекрестная энтропия")
y = col(h, "dev_f1")
b.plot(x, y, "o-", color=sea)
b.scatter(5, max(y), color=red, s=80, zorder=3)
b.set_title("Macro-F1 на валидации")
b.set_ylim(0.71, 0.733)
b.text(5, max(y) + 0.001, "0,729", ha="center")
for ax in [a, b]:
    ax.set(xticks=x, xlabel="Эпоха")
    ax.grid(axis="y", alpha=0.15)
save(f, "learning")
m = {
    "sentence": "Предложения",
    "zero": "Без примеров",
    "few": "С примерами",
    "two": "Два этапа",
    "filter": "С фильтром",
}
data = read("extraction")[:5]
x = np.arange(5)
f, a = plt.subplots(figsize=(11, 4.6))
for j, (k, l, c) in enumerate(
    [
        ("precision", "Точность", dark),
        ("recall", "Полнота", "#84babe"),
        ("f1", "F1", sea),
    ]
):
    z = a.bar(x + (j - 1) * 0.26, col(data, k), 0.24, color=c, label=l)
    a.bar_label(z, fmt="%.2f", padding=3, fontsize=9)
a.set(xticks=x, xticklabels=list(m.values()), ylim=(0, 0.85))
a.legend(ncol=3, frameon=False, loc="upper left")
a.set_title("Совпадение с 620 эталонными фактами по автоматической оценке")
save(f, "methods")
d = read("end")
f, a = plt.subplots(figsize=(11, 5.3))
x = np.arange(6)
labels = ["Граф", "Википедия", "Гибрид"]
left = np.zeros(6)
for k, l, c in [
    ("correct", "Верно", sea),
    ("wrong", "Ошибка", red),
    ("abstain", "Нет вердикта", "#bed1dd"),
    ("missed", "Нет совпадения", "#e6e8ed"),
]:
    v = col(d, k)
    z = a.barh(x, v, left=left, color=c, label=l)
    a.bar_label(
        z,
        labels=[str(int(i)) if i >= 27 else "" for i in v],
        label_type="center",
        color="white" if c in [red, sea] else dark,
    )
    left += v
a.set(
    yticks=x,
    yticklabels=[s + "  /  " + l for s in ["Эталон", "Извлечение"] for l in labels],
    xlim=(0, 600),
)
a.invert_yaxis()
a.legend(frameon=False, ncol=4, bbox_to_anchor=(0, 1.02), loc="lower left")
a.set_xlabel("595 утверждений с известной истинностью")
save(f, "pipeline")
