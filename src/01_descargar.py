"""Descarga partidos y eventos de StatsBomb Open Data a datos/raw (caché local)."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMMIT = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"  # versión fija de los datos
BASE = f"https://raw.githubusercontent.com/statsbomb/open-data/{COMMIT}/data"
RAW = Path(__file__).resolve().parents[1] / "datos" / "raw"
# liga: (competition_id, season_id, partidos esperados)
LIGAS = {
    "La Liga": (11, 27, 380),
    "Premier League": (2, 27, 380),
    "Serie A": (12, 27, 380),
    "Ligue 1": (7, 27, 377),
}


def bajar(ruta):
    """Devuelve el JSON desde la caché; si no está, lo descarga y lo valida."""
    destino = RAW / ruta
    if not destino.exists():
        for intento in range(5):
            try:
                with urllib.request.urlopen(f"{BASE}/{ruta}", timeout=60) as r:
                    datos = r.read()
                json.loads(datos)
                break
            except Exception:
                if intento == 4:
                    raise
                time.sleep(2 ** intento)
        destino.parent.mkdir(parents=True, exist_ok=True)
        tmp = destino.with_suffix(".tmp")
        tmp.write_bytes(datos)
        tmp.replace(destino)
    return destino


def main():
    ok = True
    for liga, (comp, temp, esperados) in LIGAS.items():
        partidos = json.loads(bajar(f"matches/{comp}/{temp}.json").read_text("utf-8"))
        ids = {p["match_id"] for p in partidos}
        errores = []

        def tarea(i):
            try:
                bajar(f"events/{i}.json")
            except Exception as e:
                errores.append((i, repr(e)))

        with ThreadPoolExecutor(16) as ex:
            list(ex.map(tarea, sorted(ids)))
        bien = len(ids) == len(partidos) == esperados and not errores
        ok &= bien
        print(f"{liga}: {len(ids)} partidos (esperados {esperados}), errores: {errores} {'OK' if bien else 'REVISAR'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
