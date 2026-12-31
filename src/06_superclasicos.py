"""Aplica el modelo final (sin reentrenar) a los dos Superclásicos de StatsBomb Open Data."""
import importlib.util, json
from pathlib import Path
import joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "resultados"


def cargar(nombre):
    s = importlib.util.spec_from_file_location(nombre[3:], RAIZ / "src" / f"{nombre}.py")
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


tiros, cv = cargar("02_armar_tiros"), cargar("03_validacion_cruzada")
PARTIDOS = [(81, 275, 3889082), (81, 48, 3889115)]  # 1981 y 1997
modelo = joblib.load(RES / "modelo_final.joblib")

partes, fichas = [], []
for comp, temp, mid in PARTIDOS:
    p = next(x for x in json.loads(tiros._m.bajar(f"matches/{comp}/{temp}.json").read_text("utf-8")) if x["match_id"] == mid)
    ruta = tiros._m.bajar(f"events/{mid}.json")
    filas, difiere, _ = tiros.procesar(("Superclásico", p))
    print(mid, "marcador coincide con eventos:", difiere is None, difiere or "")
    ev = json.loads(ruta.read_bytes())
    seg = {e["id"]: e["minute"] + e["second"] / 60 for e in ev}
    # Goles en contra: valen en el marcador pero no son tiros
    ec = [(seg[e["id"]], e["team"]["name"]) for e in ev if e["type"]["name"] == "Own Goal For"]
    fin1 = max(seg[e["id"]] for e in ev if e["period"] == 1)
    fin = max(seg[e["id"]] for e in ev)
    d = pd.DataFrame(filas); d["fecha"] = p["match_date"]; d["t"] = d.id.map(seg); partes.append(d)
    fichas.append((mid, p["match_date"], p["home_team"]["home_team_name"], p["home_score"],
                   p["away_score"], p["away_team"]["away_team_name"], ec, fin1, fin))
d = pd.concat(partes, ignore_index=True)
print(pd.crosstab([d.fecha, d.equipo], d.tipo_tiro))
fuera = ~d.tipo_tiro.isin(["Open Play", "Free Kick"])
print("Excluidos:", fuera.sum()); d = d[~fuera].copy()
d["tiro_libre"] = (d.tipo_tiro == "Free Kick").astype(int)
X = cv.variables(d)
print("Faltantes:", int(X.isna().sum().sum()))
d["xg_modelo"] = modelo.predict_proba(X)[:, 1]
E = pd.read_parquet(RAIZ / "datos" / "tiros.parquet"); XE = cv.variables(E[E.liga != cv.PRUEBA])
print("Valores fuera del rango de entrenamiento:", ((X < XE.min()) | (X > XE.max())).sum().to_dict())
print("Medias Superclásicos / entrenamiento:\n", pd.DataFrame({"sup": X.mean(), "entr": XE.mean()}).round(3))

r = d.groupby(["fecha", "equipo"]).agg(tiros=("gol", "size"), goles_de_tiro=("gol", "sum"),
      xg_modelo=("xg_modelo", "sum"), xg_statsbomb=("statsbomb_xg", "sum"), distancia_media=("distancia", "mean"))
r["xg_por_tiro"] = r.xg_modelo / r.tiros
r.reset_index().to_csv(RES / "superclasicos_resumen.csv", index=False); print(r.round(3).to_string())
cols = ["fecha", "periodo", "minuto", "equipo", "jugador", "parte_cuerpo", "tipo_tiro", "distancia", "rivales_triangulo", "gol", "xg_modelo", "statsbomb_xg"]
d.sort_values(["fecha", "periodo", "t"])[cols].to_csv(RES / "superclasicos_tiros.csv", index=False)
print(d.sort_values("xg_modelo", ascending=False).head(12)[cols].round(3).to_string())
print("Goles:\n", d[d.gol == 1].sort_values(["fecha", "t"])[cols].round(3).to_string())
print("Goles en contra:", [(f[1], f[6]) for f in fichas])
print("log loss (56 tiros, solo orientativo):", {c: round(float(-np.mean(np.where(d.gol == 1, np.log(d[c]), np.log(1 - d[c])))), 4) for c in ("xg_modelo", "statsbomb_xg")},
      "| correlación:", round(d.xg_modelo.corr(d.statsbomb_xg), 3), "| dif. abs. media:", round((d.xg_modelo - d.statsbomb_xg).abs().mean(), 3))

# xG acumulado. El segundo tiempo se dibuja a continuación del descuento del primero.
COL = {"Boca Juniors": "#257de0", "River Plate": "#ec4647"}; T, S = "#191919", "#666666"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": T})
coma = lambda v: f"{v:.2f}".replace(".", ",")
fig, axs = plt.subplots(1, 2, figsize=(12, 5.6), facecolor="white", sharey=True)
tope = d.groupby(["fecha", "equipo"]).xg_modelo.sum().max() * 1.18
totales = d.groupby(["match_id", "equipo"]).xg_modelo.sum()
for ax, (mid, fecha, loc, gl, gv, vis, ec, fin1, fin) in zip(axs, fichas):
    corr = max(0, fin1 - 45)
    pos = lambda t, per: t + (corr if per == 2 else 0)
    fx = fin + corr
    for eq in (loc, vis):
        q = d[(d.match_id == mid) & (d.equipo == eq)].sort_values(["periodo", "t"])
        x = [pos(t, p) for t, p in zip(q.t, q.periodo)]; y = q.xg_modelo.cumsum().to_numpy()
        ax.step([0, *x, fx], [0, *y, y[-1]], where="post", color=COL[eq], lw=2, label=eq, zorder=3)
        g = q.gol.to_numpy() == 1
        ax.scatter(np.array(x)[g], y[g], s=75, color=COL[eq], ec="white", lw=1.5, zorder=4)
        ax.annotate(f"{eq} {coma(y[-1])}", (fx, y[-1]), xytext=(6, 7 if y[-1] == totales[mid].max() else -7), textcoords="offset points", va="center", fontsize=10)
    ax.axvline(45 + corr, color="#9c9c9c", lw=1, ls=(0, (4, 3))); ax.text(46 + corr, tope * .96, "2.º tiempo", color=S, fontsize=9)
    ax.set_title(f"{'/'.join(reversed(fecha.split('-')))}: {loc} {gl}-{gv} {vis}", loc="left", fontsize=11)
    ax.set(xlim=(0, fx), ylim=(0, tope)); ax.set_xticks([0, 15, 30, 45 + corr, 60 + corr, 75 + corr, 90 + corr], [0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel("Minuto", color=S); ax.grid(axis="y", color="#ececec", lw=.8); ax.tick_params(colors=S, length=0, labelleft=True)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    for s in ax.spines.values(): s.set_visible(False)
axs[0].set_ylabel("xG acumulado", color=S); axs[0].scatter([], [], s=75, color=S, ec="white", label="Gol"); axs[0].legend(frameon=False, loc="upper left")
fig.suptitle("xG acumulado en los dos Superclásicos", x=.05, ha="left", fontsize=13, fontweight="bold")
fig.text(.05, .015, "Modelo gradient boosting entrenado con ligas europeas 2015/16. Datos: StatsBomb Open Data.", color=S, fontsize=9)
fig.tight_layout(rect=(.03, .05, .97, .97), w_pad=6); fig.savefig(RES / "superclasicos_xg.png", dpi=150)
