"""Curva de calibración en Ligue 1: 10 grupos de igual tamaño, IC 95 % de Wilson."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
d = pd.read_parquet(RAIZ / "datos" / "pred_ligue1.parquet")
SERIES = [("modelo", "Gradient boosting", "#257de0", "o"), ("statsbomb_xg", "StatsBomb xG", "#f47230", "s")]
T, S = "#191919", "#666666"
filas = []
for col, nom, *_ in SERIES:
    g = d.groupby(pd.qcut(d[col], 10, labels=False, duplicates="drop"))
    t = g.agg(tiros=("gol", "size"), goles=("gol", "sum"), xg_medio=(col, "mean"), tasa_real=("gol", "mean"))
    z, n, p = 1.96, t.tiros, t.tasa_real
    c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    filas.append(t.assign(serie=nom, ic_inf=c-h, ic_sup=c+h).reset_index(names="grupo"))
tab = pd.concat(filas); tab.to_csv(RAIZ / "resultados" / "calibracion_ligue1.csv", index=False)
print(tab.round(4).to_string())

plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": T})
fig, axs = plt.subplots(1, 2, figsize=(11, 6), facecolor="white")
for ax, lim, tit in zip(axs, (0.55, 0.15), ("Todos los grupos", "Detalle: xG menor a 0,15")):
    ax.plot([0, lim], [0, lim], color="#9c9c9c", lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate("calibración perfecta", (lim*.76, lim*.76), xytext=(8, -14), textcoords="offset points", color=S, fontsize=9)
    for col, nom, color, mk in SERIES:
        t = tab[tab.serie == nom]
        ax.errorbar(t.xg_medio, t.tasa_real, yerr=[t.tasa_real-t.ic_inf, t.ic_sup-t.tasa_real], color=color,
                    lw=2, elinewidth=1, marker=mk, ms=8, mec="white", mew=1.5, label=nom, zorder=3)
    ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal")
    ax.set_title(tit, loc="left", fontsize=11, color=T)
    ax.set_xlabel("xG medio del grupo", color=S); ax.set_ylabel("Proporción real de goles", color=S)
    ax.xaxis.set_major_locator(plt.MultipleLocator(.1 if lim > .2 else .05))
    ax.yaxis.set_major_locator(plt.MultipleLocator(.1 if lim > .2 else .05))
    f = plt.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    ax.xaxis.set_major_formatter(f); ax.yaxis.set_major_formatter(f)
    ax.grid(color="#ececec", lw=.8); ax.set_axisbelow(True); ax.tick_params(colors=S, length=0)
    for s in ax.spines.values(): s.set_visible(False)
axs[0].legend(frameon=False, loc="upper left")
fig.suptitle(f"Calibración en Ligue 1 2015/16 (prueba final, " + f"{len(d):,}".replace(",", ".") + " tiros sin penales)",
             x=.06, ha="left", fontsize=13, fontweight="bold")
fig.text(.06, .015, "10 grupos de igual cantidad de tiros por modelo. Barras: IC 95 % (Wilson). Datos: StatsBomb Open Data.", color=S, fontsize=9)
fig.tight_layout(rect=(.04, .07, 1, .97))
fig.savefig(RAIZ / "resultados" / "calibracion_ligue1.png", dpi=150)
