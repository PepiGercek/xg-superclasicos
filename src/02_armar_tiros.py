"""Construye datos/tiros.parquet (un tiro por fila) e informa controles de calidad."""
import importlib.util, json, math, os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "datos" / "raw"
_s = importlib.util.spec_from_file_location("descargar", RAIZ / "src" / "01_descargar.py")
_m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m)
LIGAS = _m.LIGAS

# Campo StatsBomb 120x80; el equipo que tira ataca siempre hacia x=120.
PALO1, PALO2 = (120.0, 36.0), (120.0, 44.0)


def angulo_tiro(x, y):
    """Ángulo (radianes) que forman los dos palos vistos desde el tiro."""
    a = math.atan2(PALO2[1] - y, 120 - x) - math.atan2(PALO1[1] - y, 120 - x)
    return abs(a)


def en_triangulo(p, a, b, c):
    def lado(p, q, r):
        return (p[0] - r[0]) * (q[1] - r[1]) - (q[0] - r[0]) * (p[1] - r[1])
    d = [lado(p, a, b), lado(p, b, c), lado(p, c, a)]
    return not (min(d) < 0 and max(d) > 0)


def procesar(arg):
    liga, partido = arg
    mid = partido["match_id"]
    ev = json.loads((RAW / "events" / f"{mid}.json").read_bytes())
    filas, goles = [], Counter()
    for e in ev:
        tipo = e["type"]["name"]
        if tipo == "Own Goal For" and e["period"] <= 4:
            goles[e["team"]["id"]] += 1
        if tipo != "Shot":
            continue
        s = e["shot"]
        gol = s["outcome"]["name"] == "Goal"
        if gol and e["period"] <= 4:
            goles[e["team"]["id"]] += 1
        f = dict(id=e["id"], liga=liga, match_id=mid, periodo=e["period"], minuto=e["minute"],
                 equipo=e["team"]["name"], jugador=e.get("player", {}).get("name"),
                 tipo_tiro=s["type"]["name"], parte_cuerpo=s["body_part"]["name"],
                 patron=e["play_pattern"]["name"], tiene_ff="freeze_frame" in s,
                 gol=int(gol), statsbomb_xg=s.get("statsbomb_xg"))
        loc = e.get("location")
        if loc:
            x, y = loc[:2]
            f.update(x=x, y=y, distancia=math.hypot(120 - x, 40 - y), angulo=angulo_tiro(x, y))
        if "freeze_frame" in s and loc:
            ff = s["freeze_frame"]
            riv = [p for p in ff if not p["teammate"]]
            arq = [p for p in riv if p["position"]["name"] == "Goalkeeper"]
            dentro = lambda p: en_triangulo(p["location"], (x, y), PALO1, PALO2)
            f.update(n_ff=len(ff), n_rivales=len(riv), n_arqueros=len(arq),
                     rivales_triangulo=sum(dentro(p) for p in riv if p not in arq))
            if len(arq) == 1:
                gx, gy = arq[0]["location"][:2]
                # desvío: distancia del arquero a la recta tiro-centro del arco
                d = math.hypot(120 - x, 40 - y)
                desvio = abs((120 - x) * (gy - y) - (40 - y) * (gx - x)) / d if d else None
                f.update(arq_x=gx, arq_y=gy, arq_dist_arco=math.hypot(120 - gx, 40 - gy),
                         arq_dist_tiro=math.hypot(gx - x, gy - y), arq_desvio=desvio,
                         arq_en_triangulo=int(dentro(arq[0])))
        filas.append(f)
    h, a = partido["home_team"]["home_team_id"], partido["away_team"]["away_team_id"]
    marcador = (partido["home_score"], partido["away_score"])
    calc = (goles[h], goles[a])
    return filas, (None if marcador == calc else (liga, mid, marcador, calc)), max(e["period"] for e in ev)


def main():
    import pandas as pd
    tareas = [(l, p) for l, (c, t, _) in LIGAS.items()
              for p in json.loads((RAW / f"matches/{c}/{t}.json").read_text("utf-8"))]
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2))) as ex:
        res = list(ex.map(procesar, tareas, chunksize=8))
    df = pd.DataFrame([f for r in res for f in r[0]])
    df.to_parquet(RAIZ / "datos" / "tiros_todos.parquet", index=False)
    print("Partidos procesados:", len(res), "| período máximo:", max(r[2] for r in res))
    print("Marcadores que no coinciden:", [r[1] for r in res if r[1]])
    print("IDs duplicados:", df.id.duplicated().sum())
    print(pd.crosstab(df.liga, df.tipo_tiro)); print(pd.crosstab(df.liga, df.parte_cuerpo))
    # Fuera: penales y tandas (período 5). Lo que no sea jugada abierta ni tiro libre
    # directo (córner directo, saque inicial) tampoco entra: no hay categoría pedida para ellos.
    m = df[(df.tipo_tiro != "Penalty") & (df.periodo <= 4)]
    print("Excluidos por otro tipo:\n", m[~m.tipo_tiro.isin(["Open Play", "Free Kick"])]
          .groupby(["liga", "tipo_tiro"]).gol.agg(["size", "sum"]))
    m = m[m.tipo_tiro.isin(["Open Play", "Free Kick"])].copy()
    m["tiro_libre"] = (m.tipo_tiro == "Free Kick").astype(int)
    m.to_parquet(RAIZ / "datos" / "tiros.parquet", index=False)
    print(m.groupby("liga").agg(partidos=("match_id", "nunique"), tiros=("gol", "size"),
                                goles=("gol", "sum"), tasa=("gol", "mean")))
    print("Faltantes por liga:\n", m.drop(columns="liga").isna().groupby(m.liga).sum().T)
    print("Sin freeze_frame:", (~m.tiene_ff).sum(), "| n_arqueros:", m.n_arqueros.value_counts(dropna=False).to_dict())
    print("Sin arquero, por tipo/gol:\n", m[m.n_arqueros != 1].groupby(["liga", "tiene_ff"]).gol.agg(["size", "sum"]))
    print(m.describe().T.to_string())


if __name__ == "__main__":
    main()
