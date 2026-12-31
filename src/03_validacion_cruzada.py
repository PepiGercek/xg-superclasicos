"""Compara tasa media, regresión logística y gradient boosting. No toca la Ligue 1."""
import json, time
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
PRUEBA = "Ligue 1"
CONTINUAS = ["distancia", "angulo", "rivales_triangulo",
             "arq_dist_arco", "arq_dist_tiro", "arq_desvio", "arq_en_triangulo"]
BINARIAS = ["cabeza", "otra_parte", "tiro_libre"]  # referencia: pie, jugada abierta
VARS = CONTINUAS + BINARIAS
PROHIBIDAS = {"statsbomb_xg", "gol", "end_location", "duration", "outcome"}
assert not PROHIBIDAS & set(VARS)


def variables(df):
    return df.assign(cabeza=(df.parte_cuerpo == "Head").astype(int),
                     otra_parte=(df.parte_cuerpo == "Other").astype(int))[VARS].astype(float)


def modelos():
    cv = GroupKFold(5, shuffle=True, random_state=1)
    # Sin arquero en el freeze_frame: mediana del entrenamiento + indicador (logística);
    # el boosting trata el faltante de forma nativa. La tabla conserva el NaN.
    prep = ColumnTransformer([
        ("c", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), CONTINUAS),
        ("b", "passthrough", BINARIAS)])
    return {
        "Tasa media": DummyClassifier(strategy="prior"),
        "Regresión logística": GridSearchCV(
            make_pipeline(prep, LogisticRegression(max_iter=5000)),
            {"logisticregression__alpha": [100, 10, 1, 0.1]}, scoring="neg_log_loss", cv=cv, n_jobs=6),
        "Gradient boosting": GridSearchCV(
            # early_stopping=False: el corte automático de sklearn no respeta los partidos
            HistGradientBoostingClassifier(early_stopping=False, l2_regularization=1.0,
                                           learning_rate=0.05, random_state=1),
            {"max_iter": [75, 150, 300], "max_leaf_nodes": [6, 15], "min_samples_leaf": [50, 200]},
            scoring="neg_log_loss", cv=cv, n_jobs=6),
    }


def ajustar(m, X, y, g):
    return m.fit(X, y, groups=g) if isinstance(m, GridSearchCV) else m.fit(X, y)


def main():
    df = pd.read_parquet(RAIZ / "datos" / "tiros.parquet")
    df = df[df.liga != PRUEBA].reset_index(drop=True)
    X, y, g = variables(df), df.gol.to_numpy(), df.match_id.to_numpy()
    pliegue = np.zeros(len(df), int)
    oof = pd.DataFrame({"id": df.id, "liga": df.liga, "match_id": g, "gol": y,
                        "StatsBomb xG": df.statsbomb_xg})
    for k, (tr, te) in enumerate(GroupKFold(5, shuffle=True, random_state=0).split(X, y, g)):
        assert not set(g[tr]) & set(g[te])
        pliegue[te] = k
        for n, m in modelos().items():
            t = time.time(); ajustar(m, X.iloc[tr], y[tr], g[tr])
            oof.loc[te, n] = m.predict_proba(X.iloc[te])[:, 1]
            print(k, n, getattr(m, "best_params_", ""), f"{time.time()-t:.1f}s", flush=True)
    oof["pliegue"] = pliegue
    oof.to_parquet(RAIZ / "datos" / "pred_cv.parquet", index=False)
    cols = ["Tasa media", "Regresión logística", "Gradient boosting", "StatsBomb xG"]
    tab = pd.DataFrame([{ "modelo": c, "log_loss": log_loss(y, oof[c]), "brier": brier_score_loss(y, oof[c]),
        "xg_total": oof[c].sum(), "goles": int(y.sum()),
        **{f"ll_{k}": log_loss(y[pliegue == k], oof[c][pliegue == k]) for k in range(5)}} for c in cols])
    tab.to_csv(RAIZ / "resultados" / "metricas_cv.csv", index=False)
    print(tab.round(5).to_string())
    elegido = tab.iloc[:3].sort_values("log_loss").modelo.iloc[0]
    final = ajustar(modelos()[elegido], X, y, g)
    joblib.dump(final, RAIZ / "resultados" / "modelo_final.joblib")
    info = {"modelo": elegido, "criterio": "menor log loss en CV", "variables": VARS,
            "hiperparametros": getattr(final, "best_params_", {}), "tasa_entrenamiento": float(y.mean())}
    (RAIZ / "resultados" / "eleccion.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf-8")
    print(info)


if __name__ == "__main__":
    main()
