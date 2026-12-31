"""Tramos del Superclásico de 1981 y dos piezas para redes. No reentrena ni evalúa nada.

El xG sale de resultados/superclasicos_tiros.csv; las coordenadas y los segundos,
de los eventos en caché. El estilo sigue las láminas de pepinalytics.
"""
import importlib.util, json, os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "resultados"
SALIDA = RES / "redes"
FECHA, COMP, TEMP, MID = "1981-04-10", 81, 275, 3889082
BOCA, RIVER = "Boca Juniors", "River Plate"
CORTO = {"Miguel Ángel Brindisi de Marco": "Brindisi", "Diego Armando Maradona": "Maradona",
         "Juan José López": "J. J. López", "Ramón Ángel Díaz": "Ramón Díaz"}
NUM = {0: "ningún", 1: "un", 2: "dos", 3: "tres"}

# De los scripts de pepinalytics: MARINO, DORADO, blanco y secundario de la portada.
# El gris azulado de River no está en ellos.
FONDO, C_BOCA, C_RIVER = "#0B1D36", "#FFCC0B", "#7F93B8"
TEXTO, SUAVE, LINEA = "#FFFFFF", "#BDD1EA", "#506584"
W, H, ESC, M = 1080, 1350, 2, 55   # se dibuja al doble y se reduce
PIE = "Modelo propio entrenado con ligas europeas 2015/16. Datos: StatsBomb"


def coma(v):
    return f"{v:.2f}".replace(".", ",")


# ---------------------------------------------------------------- datos

def cargar():
    """Tiros del CSV (en orden cronológico) con x, y y segundos de los eventos en caché."""
    s = importlib.util.spec_from_file_location("armar_tiros", RAIZ / "src" / "02_armar_tiros.py")
    tiros = importlib.util.module_from_spec(s); s.loader.exec_module(tiros)
    d = pd.read_csv(RES / "superclasicos_tiros.csv")
    d = d[d.fecha == FECHA].reset_index(drop=True)
    partido = next(p for p in json.loads((tiros.RAW / f"matches/{COMP}/{TEMP}.json").read_text("utf-8"))
                   if p["match_id"] == MID)
    ev = json.loads((tiros.RAW / f"events/{MID}.json").read_bytes())
    seg = {e["id"]: e["minute"] + e["second"] / 60 for e in ev}
    e = pd.DataFrame(tiros.procesar(("Superclásico", partido))[0])
    e["t"] = e.id.map(seg)
    clave = ["periodo", "minuto", "equipo", "jugador", "d"]
    d["d"], e["d"] = d.distancia.round(6), e.distancia.round(6)
    u = d.merge(e[clave + ["x", "y", "t"]], on=clave, how="left", validate="one_to_one")
    assert len(u) == len(d) == len(e) and u[["x", "y", "t"]].notna().all().all()
    assert (u.sort_values(["periodo", "t"], kind="stable").index == u.index).all()
    fin1 = max(seg[k["id"]] for k in ev if k["period"] == 1)
    corr = max(0, fin1 - 45)       # el 2.º tiempo va a continuación del descuento del 1.º
    u["pos"] = u.t + np.where(u.periodo == 2, corr, 0)
    return u, corr, max(seg.values()) + corr


def tramos(d):
    """Antes del 1-0; del 1-0 al 3-0 inclusive; después del 3-0."""
    g = d.index[d.gol == 1]
    assert len(g) == 3 and (d.equipo[g] == BOCA).all()
    nombre = np.where(d.index < g[0], "Antes del 1-0", np.where(d.index <= g[2], "Del 1-0 al 3-0", "Después del 3-0"))
    t = d.groupby([nombre, "equipo"])[["xg_modelo", "statsbomb_xg"]].sum().unstack()
    t = t.loc[["Antes del 1-0", "Del 1-0 al 3-0", "Después del 3-0"]]
    n = d.groupby([nombre, "equipo"]).size().unstack().loc[t.index]
    assert np.allclose(t.sum(), d.groupby("equipo")[["xg_modelo", "statsbomb_xg"]].sum().unstack())
    r = pd.read_csv(RES / "superclasicos_resumen.csv").query("fecha == @FECHA").set_index("equipo")
    for eq in (BOCA, RIVER):       # contra los totales ya publicados
        assert np.isclose(t[("xg_modelo", eq)].sum(), r.xg_modelo[eq])
        assert np.isclose(t[("statsbomb_xg", eq)].sum(), r.xg_statsbomb[eq])
    return t, n


# ---------------------------------------------------------------- lienzo

@lru_cache(maxsize=None)
def fuente(estilo, tam):
    archivo = {"titulo": "impact", "condensada": "bahnschrift", "marca": "seguibli"}[estilo]
    f = ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / f"{archivo}.ttf"), round(tam * ESC))
    if archivo == "bahnschrift":
        f.set_variation_by_axes([700, 80])
    return f


def textura():
    """Pliegues suaves en diagonal y trama fina, como el fondo de las láminas. Sin fotos."""
    rng = np.random.default_rng(1981)
    w, h = W * ESC, H * ESC
    lado = int(np.hypot(w, h)) + 8
    campo = np.zeros((lado, lado), np.float32)
    for (a, b), peso in (((5, 3), 1), ((11, 4), .6), ((26, 7), .25)):
        ruido = Image.fromarray(rng.normal(size=(a, b)).astype(np.float32))
        campo += peso * np.asarray(ruido.resize((lado, lado), Image.Resampling.BICUBIC))
    campo = np.asarray(Image.fromarray(campo).rotate(38, Image.Resampling.BICUBIC))
    i, j = (lado - h) // 2, (lado - w) // 2
    campo = campo[i:i + h, j:j + w]
    campo = np.clip((campo - campo.mean()) / campo.std(), -2, 2) / 2
    yy, xx = np.mgrid[0:h, 0:w]
    trama = np.where(((xx + yy) // 3) % 3 == 0, 1.0, 0.0) + rng.normal(0, .35, (h, w))
    base = np.array(Image.new("RGB", (1, 1), FONDO).getpixel((0, 0)), float)
    img = base + campo[..., None] * np.array([5, 10, 19]) + trama[..., None] * np.array([1.6, 2.2, 3.2])
    return Image.fromarray(np.uint8(np.clip(img, 0, 255)))


class Lienzo:
    def __init__(self, fondo):
        self.im = fondo.copy(); self.d = ImageDraw.Draw(self.im, "RGBA"); self.cajas = []

    def texto(self, x, y, txt, tam, color=TEXTO, estilo="condensada", ancla="ls", ancho=None, borde=False):
        while ancho and fuente(estilo, tam).getlength(txt) > ancho * ESC:
            tam -= 1
        assert tam >= 22, f"Texto menor a 22 px: {txt}"
        f, p = fuente(estilo, tam), (round(x * ESC), round(y * ESC))
        kw = dict(stroke_width=3 * ESC, stroke_fill=FONDO) if borde else {}
        self.d.text(p, txt, font=f, fill=color, anchor=ancla, **kw)
        c = [v / ESC for v in self.d.textbbox(p, txt, font=f, anchor=ancla)]
        self.reservar(c, txt)
        return c

    def reservar(self, c, nombre):
        assert c[0] >= 40 and c[1] >= 35 and c[2] <= W - 40 and c[3] <= H - 35, f"Fuera de margen: {nombre} {c}"
        for o, n in self.cajas:
            assert c[2] <= o[0] or o[2] <= c[0] or c[3] <= o[1] or o[3] <= c[1], f"Encimados: {nombre} / {n}"
        self.cajas.append((c, nombre))

    def linea(self, pts, color, ancho):
        self.d.line([(round(x * ESC), round(y * ESC)) for x, y in pts], fill=color, width=round(ancho * ESC), joint="curve")

    def rect(self, a, b, c, d, **kw):
        if "width" in kw: kw["width"] = round(kw["width"] * ESC)
        self.d.rectangle([round(v * ESC) for v in (a, b, c, d)], **kw)

    def disco(self, x, y, r, **kw):
        if "width" in kw: kw["width"] = round(kw["width"] * ESC)
        self.d.ellipse([round(v * ESC) for v in (x - r, y - r, x + r, y + r)], **kw)

    def gol(self, x, y, r, color):
        """Relleno y anillo separado por un aire del color del fondo."""
        self.disco(x, y, r + 8, fill=color); self.disco(x, y, r + 4.5, fill=FONDO); self.disco(x, y, r, fill=color)

    def pie(self):
        self.linea([(M, 1203), (W - M, 1203)], LINEA, 1.5)
        self.texto(M, 1240, PIE, 28, SUAVE, ancho=W - 2 * M)
        with Image.open(RAIZ / "img" / "statsbomb-logo.png") as f:
            logo = f.convert("RGBA")
        alto = 32; ancho = alto * logo.width / logo.height
        # El logo es la versión para fondo claro: va sobre blanco, sin tocar sus colores.
        self.rect(M, 1259, M + ancho + 24, 1259 + alto + 18, fill="#FFFFFF")
        self.reservar((M, 1259, M + ancho + 24, 1259 + alto + 18), "logo")
        logo = logo.resize((round(ancho * ESC), alto * ESC), Image.Resampling.LANCZOS)
        self.im.paste(logo, ((M + 12) * ESC, 1268 * ESC), logo)
        self.texto(W - M, 1284, "@pepinalytics", 38, TEXTO, "marca", "rm")

    def guardar(self, nombre):
        SALIDA.mkdir(parents=True, exist_ok=True)
        self.im.resize((W, H), Image.Resampling.LANCZOS).save(SALIDA / nombre)


# ---------------------------------------------------------------- pieza 01

def pieza_minutos(d, corr, fin, t, fondo):
    L = Lienzo(fondo)
    L.texto(M - 2, 158, "DOCE MINUTOS", 128, estilo="titulo")
    L.texto(M, 236, "QUE DEFINIERON UN SUPERCLÁSICO", 70, estilo="titulo", ancho=W - 2 * M)
    L.texto(M, 292, "Boca 3-0 River, 10 de abril de 1981. xG acumulado", 38, SUAVE)

    izq, der, arr, aba, tope = 118, 868, 350, 1120, 1.5
    X = lambda m: izq + (der - izq) * m / fin
    Y = lambda v: aba - (aba - arr) * v / tope
    goles = d[d.gol == 1]
    L.rect(X(goles.pos.iloc[0]), arr, X(goles.pos.iloc[-1]), aba, fill=(255, 255, 255, 20))
    for v in (0, .5, 1, 1.5):
        L.linea([(izq, Y(v)), (der, Y(v))], "#8FA6C6" if v == 0 else "#33475F", 2 if v == 0 else 1)
        L.texto(izq - 14, Y(v), f"{v:.1f}".replace(".", ","), 28, SUAVE, ancla="rm")
    for m in (0, 15, 30, 45, 60, 75, 90):
        x = X(m + (corr if m > 45 else 0))
        L.linea([(x, aba), (x, aba + 8)], "#8FA6C6", 2)
        L.texto(x, aba + 18, str(m), 28, SUAVE, ancla="mt")
    L.texto(W - M, aba + 18, "Minuto", 28, SUAVE, ancla="rt")

    fines = {}
    for eq, col in ((RIVER, C_RIVER), (BOCA, C_BOCA)):
        q = d[d.equipo == eq]; pts, y = [(X(0), Y(0))], 0
        for p, xg in zip(q.pos, q.xg_modelo):
            pts.append((X(p), Y(y))); y += xg; pts.append((X(p), Y(y)))
        L.linea(pts + [(der, Y(y))], col, 6); fines[eq] = y
    for eq, col, nom in ((RIVER, C_RIVER, "River"), (BOCA, C_BOCA, "Boca")):
        L.texto(der + 14, Y(fines[eq]) + (-6 if eq == RIVER else 6), f"{nom} {coma(fines[eq])}", 40, col, ancla="lm")

    acum = d[d.equipo == BOCA].xg_modelo.cumsum()
    for n, (i, g) in enumerate(goles.iterrows(), 1):
        x, y = X(g.pos), Y(acum[i])
        L.gol(x, y, 9, C_BOCA)
        rot = f"{n}-0  {CORTO[g.jugador]} {g.minuto}'"
        if n == 3:
            L.texto(x - 28, y, rot, 34, C_BOCA, ancla="rm", borde=True)
        else:
            L.texto(x + 24, y + 28, rot, 34, C_BOCA, ancla="lm")

    # Anotación: xG de River con el partido ya 3-0, unida al tramo en que lo sumó
    post = t.loc["Después del 3-0", ("xg_modelo", RIVER)]
    ult = d[(d.equipo == RIVER) & (d.index > goles.index[-1])].iloc[-1]
    ya = Y(fines[RIVER] - ult.xg_modelo / 2)
    c = L.texto(X(50), ya, coma(post), 84, C_RIVER, "titulo", "rm")
    L.texto(c[0] - 18, ya - 20, "xG de River", 34, TEXTO, ancla="rm")
    L.texto(c[0] - 18, ya + 20, "después del 3-0", 34, TEXTO, ancla="rm")
    L.linea([(c[2] + 14, ya), (X(ult.pos) - 6, ya)], C_RIVER, 2)
    L.pie(); L.guardar("01_doce_minutos.png")


# ---------------------------------------------------------------- pieza 02

def pieza_mapa(d, fondo):
    L = Lienzo(fondo)
    L.texto(M - 1, 128, "MISMOS TIROS, DISTINTO FINAL", 112, estilo="titulo", ancho=W - 2 * M)
    n, g = d.groupby("equipo").size(), d.groupby("equipo").gol.sum()
    assert n[BOCA] == n[RIVER] and g[RIVER] == 0
    L.texto(M, 190, f"{n[BOCA]} tiros por lado. Boca hizo {NUM[g[BOCA]]} goles; River, ninguno", 38, SUAVE)

    esc = (W - 2 * M) / 120; arr = 392
    X, Y = (lambda x: M + x * esc), (lambda y: arr + y * esc)
    xg = d.groupby("equipo").xg_modelo.sum()
    for x, anc, eq, col in ((M, "l", RIVER, C_RIVER), (W - M, "r", BOCA, C_BOCA)):
        L.texto(x, 306, eq.split()[0].upper(), 66, col, "titulo", anc + "s")
        L.texto(x, 354, f"xG {coma(xg[eq])}  ·  ataca hacia este arco", 32, SUAVE, ancla=anc + "s")

    campo = "#5F7797"
    L.rect(X(0), Y(0), X(120), Y(80), fill=(255, 255, 255, 9), outline=campo, width=2)
    L.linea([(X(60), Y(0)), (X(60), Y(80))], campo, 2)
    L.disco(X(60), Y(40), 10 * esc, outline=campo, width=2)
    L.disco(X(60), Y(40), 4, fill=campo)
    for s in (0, 1):
        f = lambda x: X(120 - x if s else x)
        for prof, a, b in ((18, 18, 62), (6, 30, 50)):
            L.rect(min(f(0), f(prof)), Y(a), max(f(0), f(prof)), Y(b), outline=campo, width=2)
        L.disco(f(12), Y(40), 3.5, fill=campo)
        ang = np.degrees(np.arccos(.6)); c0 = 180 if s else 0
        L.d.arc([round(v * ESC) for v in (f(12) - 10 * esc, Y(30), f(12) + 10 * esc, Y(50))],
                c0 - ang, c0 + ang, fill=campo, width=2 * ESC)
        fuera = 7 if s else -7
        L.linea([(f(0) + fuera, Y(36)), (f(0) + fuera, Y(44))], TEXTO, 7)

    radio = lambda v: 50 * np.sqrt(v)      # área proporcional al xG
    P = {}
    for i, s in d.sort_values("xg_modelo", ascending=False).iterrows():
        x, y = (X(s.x), Y(s.y)) if s.equipo == BOCA else (X(120 - s.x), Y(80 - s.y))
        r, col = radio(s.xg_modelo), C_BOCA if s.equipo == BOCA else C_RIVER
        P[i] = (x, y, r)
        if s.gol: L.gol(x, y, r, col)
        else: L.disco(x, y, r, outline=col, width=3)
    top = d[d.equipo == RIVER].nlargest(2, "xg_modelo").index
    for i in [*d.index[d.gol == 1], *top]:
        s = d.loc[i]
        dx, dy, anc, guia = ROTULOS[(CORTO[s.jugador], s.minuto)]
        (x, y, r), dist = P[i], np.hypot(dx, dy)
        if guia:
            L.linea([(x + dx / dist * r, y + dy / dist * r), (x + dx, y + dy)], TEXTO, 2)
        c = L.texto(x + dx + (8 if guia else 0), y + dy, f"{CORTO[s.jugador]} {s.minuto}' · {coma(s.xg_modelo)}",
                    32, TEXTO, ancla=anc, borde=True)
        for j, (cx, cy, cr) in P.items():      # ningún rótulo puede tapar un tiro
            cerca = np.hypot(cx - np.clip(cx, c[0], c[2]), cy - np.clip(cy, c[1], c[3]))
            assert cerca > cr + (8 if d.gol[j] else 1.5), f"{s.jugador} {s.minuto} tapa el tiro {j}"

    y0 = Y(80) + 88
    L.texto(M, y0, "Tamaño = xG", 32, SUAVE, ancla="lm")
    x = 290
    for v in (.05, .20, .50):
        r = radio(v); L.disco(x + r, y0, r, outline=TEXTO, width=3)
        c = L.texto(x + 2 * r + 12, y0, coma(v), 32, TEXTO, ancla="lm"); x = c[2] + 40
    L.gol(x + 30, y0, 13, TEXTO); c = L.texto(x + 62, y0, "Gol", 32, TEXTO, ancla="lm")
    L.disco(c[2] + 53, y0, 13, outline=TEXTO, width=3); L.texto(c[2] + 78, y0, "Sin gol", 32, TEXTO, ancla="lm")
    L.pie(); L.guardar("02_mapa_de_tiros.png")


# Desplazamiento de cada rótulo respecto del tiro (px), ancla y si lleva línea guía
ROTULOS = {("Brindisi", 55): (5, 48, "rm", False), ("Brindisi", 60): (45, -42, "rm", False),
           ("Maradona", 67): (37, -66, "rm", False),
           ("J. J. López", 68): (58, 44, "lm", True), ("Ramón Díaz", 72): (55, -3, "lm", True)}


def main():
    d, corr, fin = cargar()
    t, n = tramos(d)
    print(t.round(3).to_string()); print("Suma", t.sum().round(3).to_dict()); print(n)
    g = d[d.gol == 1]
    print("Goles:", [(CORTO[j], round(m, 2)) for j, m in zip(g.jugador, g.t)], "| del 1-0 al 3-0:", round(g.t.iloc[-1] - g.t.iloc[0], 2), "min")
    assert round(g.t.iloc[-1] - g.t.iloc[0]) == 12, "El título dice doce minutos"
    r = t["xg_modelo", RIVER], t["statsbomb_xg", RIVER]
    print("River después del 3-0, % de su xG:", [round(100 * v.iloc[-1] / v.sum(), 1) for v in r])
    fondo = textura()
    pieza_minutos(d, corr, fin, t, fondo); pieza_mapa(d, fondo)


if __name__ == "__main__":
    main()
