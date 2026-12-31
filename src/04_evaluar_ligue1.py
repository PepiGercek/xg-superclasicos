"""Evaluación ÚNICA del modelo elegido en la Ligue 1. Se niega a correr dos veces."""
import importlib.util, json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import brier_score_loss, log_loss

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "resultados"
SALIDA = RES / "metricas_ligue1.csv"
if SALIDA.exists():
    sys.exit("La Ligue 1 ya fue evaluada; no se repite.")
_s = importlib.util.spec_from_file_location("cv", RAIZ / "src" / "03_validacion_cruzada.py")
cv = importlib.util.module_from_spec(_s); _s.loader.exec_module(cv)


def recalibracion(y, p):
    """Intercepto y pendiente de la regresión logística de gol sobre logit(p). Ideal: 0 y 1."""
    z = np.log(p / (1 - p))
    f = lambda b: np.mean(np.logaddexp(0, b[0] + b[1] * z) - y * (b[0] + b[1] * z))
    return minimize(f, [0.0, 1.0]).x


info = json.loads((RES / "eleccion.json").read_text("utf-8"))
modelo = joblib.load(RES / "modelo_final.joblib")
df = pd.read_parquet(RAIZ / "datos" / "tiros.parquet")
df = df[df.liga == cv.PRUEBA].reset_index(drop=True)
y = df.gol.to_numpy()
P = {"Tasa media (entrenamiento)": np.full(len(df), info["tasa_entrenamiento"]),
     info["modelo"]: modelo.predict_proba(cv.variables(df))[:, 1],
     "StatsBomb xG": df.statsbomb_xg.to_numpy()}
filas = []
for n, p in P.items():
    a, b = recalibracion(y, p) if np.ptp(p) > 0 else (np.nan, np.nan)
    filas.append(dict(modelo=n, tiros=len(y), goles=int(y.sum()), xg_total=p.sum(),
                      log_loss=log_loss(y, p), brier=brier_score_loss(y, p), intercepto=a, pendiente=b))
tab = pd.DataFrame(filas)

# Intervalos: bootstrap remuestreando partidos completos
m = pd.factorize(df.match_id)[0]; k = m.max() + 1
rng = np.random.default_rng(0)
W = rng.multinomial(k, np.ones(k) / k, size=4000)
suma = lambda v: np.bincount(m, v, k)
nt = W @ suma(np.ones(len(y)))
ll = {n: -(y * np.log(p) + (1 - y) * np.log(1 - p)) for n, p in P.items()}
br = {n: (y - p) ** 2 for n, p in P.items()}
ic = lambda v: np.percentile(W @ suma(v) / nt, [2.5, 97.5]).round(5).tolist()
e = info["modelo"]
difs = {f"{met}: {e} - {o}": {"dif": float((d[e] - d[o]).mean()), "ic95": ic(d[e] - d[o])}
        for met, d in (("log_loss", ll), ("brier", br)) for o in P if o != e}
tab.to_csv(SALIDA, index=False)
(RES / "diferencias_ligue1.json").write_text(json.dumps(difs, ensure_ascii=False, indent=2), "utf-8")
pd.DataFrame({"id": df.id, "match_id": df.match_id, "gol": y, "modelo": P[e],
              "statsbomb_xg": P["StatsBomb xG"]}).to_parquet(RAIZ / "datos" / "pred_ligue1.parquet", index=False)
print(tab.round(5).to_string()); print(json.dumps(difs, ensure_ascii=False, indent=1))
