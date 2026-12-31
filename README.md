# xG de dos Superclásicos

Un modelo de goles esperados (xG) entrenado con tres ligas europeas de 2015/16, probado en una cuarta y aplicado a dos Boca-River históricos: el de abril de 1981 y el de octubre de 1997.

**Boca ganó los dos partidos, aunque en el total de cada uno el modelo le da algo más de xG a River.** En 1981 ese total engaña: hasta el 3-0 Boca había generado más (0,99 contra 0,62), y más de la mitad del xG de River llegó después. En 1997 River generó algo más.

<a href="https://github.com/statsbomb/open-data"><img src="img/statsbomb-logo.png" alt="StatsBomb" width="260"></a>

Fuente de los datos: [StatsBomb Open Data](https://github.com/statsbomb/open-data).

## Los Superclásicos

| Partido | Equipo | Tiros | Goles | xG del modelo | xG de StatsBomb |
|---|---|---:|---:|---:|---:|
| 10/04/1981 | Boca Juniors | 12 | 3 | 1,30 | 1,48 |
| | River Plate | 12 | 0 | 1,39 | 1,38 |
| 25/10/1997 | River Plate | 21 | 1 | 1,93 | 1,84 |
| | Boca Juniors | 11 | 2 | 1,60 | 1,42 |

![xG acumulado de Boca y River en los dos partidos](resultados/superclasicos_xg.png)

- **1981, Boca 3-0:** en el total del partido, el modelo le da una ventaja mínima a River y StatsBomb se la da a Boca, así que lo razonable es hablar de paridad. Esa paridad es solo del total: por tramos, el partido fue otro ([ver abajo](#1981-por-tramos)).
- **1997, River 1-2:** River tiró casi el doble, pero con menos peligro por remate (0,09 de xG contra 0,15). Cerca de 0,46 de su xG llegó desde el minuto 91, ya en desventaja.

### 1981 por tramos

| Tramo | Boca, modelo | River, modelo | Boca, StatsBomb | River, StatsBomb |
|---|---:|---:|---:|---:|
| Antes del 1-0 | 0,20 | 0,51 | 0,17 | 0,45 |
| Del 1-0 al 3-0 | 0,79 | 0,12 | 1,14 | 0,09 |
| Después del 3-0 | 0,31 | 0,77 | 0,17 | 0,84 |
| **Total** | **1,30** | **1,39** | **1,48** | **1,38** |

El segundo tramo incluye los tiros de los tres goles. Los totales se calculan sin redondear, por lo que alguna suma puede diferir en 0,01.

River generó más antes del primer gol. En los doce minutos que van del 1-0 al 3-0, Boca sumó 0,79 de xG contra 0,12. Buena parte del xG de River llegó con el partido ya 3-0: 0,77 de 1,39, el 55 % (61 % según StatsBomb), en solo dos tiros, de Juan José López y Ramón Díaz. Por eso la paridad del total no describe cómo se definió el partido.

<p>
  <a href="resultados/redes/01_doce_minutos.png"><img src="resultados/redes/01_doce_minutos.png" alt="xG acumulado de Boca y River en 1981, con los tres goles de Boca entre los minutos 55 y 67" width="49%"></a>
  <a href="resultados/redes/02_mapa_de_tiros.png"><img src="resultados/redes/02_mapa_de_tiros.png" alt="Mapa de los 12 tiros de Boca y los 12 de River en 1981, con el tamaño según el xG" width="49%"></a>
</p>

## Qué tan bueno es el modelo

Se compararon tres opciones con validación cruzada agrupada por partido, sobre 28.761 tiros de La Liga, Premier League y Serie A. Ganó el gradient boosting. En log loss y Brier, menos es mejor.

| Validación cruzada | Log loss | Brier |
|---|---:|---:|
| Tasa media de gol | 0,3126 | 0,0855 |
| Regresión logística | 0,2557 | 0,0727 |
| **Gradient boosting** | **0,2521** | **0,0714** |
| StatsBomb xG (referencia) | 0,2453 | 0,0693 |

Después se evaluó una sola vez en la Ligue 1, que no se había usado en ningún paso previo: 8.720 tiros y 851 goles.

| Prueba final (Ligue 1) | Log loss | Brier | xG total |
|---|---:|---:|---:|
| Tasa media de gol | 0,3198 | 0,0881 | 823 |
| **Gradient boosting** | **0,2574** | **0,0727** | **828** |
| StatsBomb xG (referencia) | 0,2558 | 0,0718 | 804 |

La diferencia de log loss con StatsBomb es de 0,0016 (IC 95 %: −0,0018 a 0,0050), por lo que no es concluyente.

![Curva de calibración en la Ligue 1](resultados/calibracion_ligue1.png)

## Cómo funciona

**Datos de entrenamiento y prueba**

| Liga 2015/16 | Uso | Partidos | Tiros | Goles |
|---|---|---:|---:|---:|
| La Liga | Entrenamiento | 380 | 9.070 | 945 |
| Premier League | Entrenamiento | 380 | 9.816 | 913 |
| Serie A | Entrenamiento | 380 | 9.875 | 857 |
| Ligue 1 | Prueba final | 377 | 8.720 | 851 |

No se cuentan los penales (400) ni los córners directos (7).

**Variables:** distancia y ángulo de tiro, parte del cuerpo, jugada abierta o tiro libre directo, rivales dentro del triángulo entre la pelota y los palos (sin contar al arquero) y posición del arquero. El modelo no usa `statsbomb_xg`, que solo sirve para comparar, ni nada que se conozca después del tiro.

## Límites

- El modelo aprendió de Europa 2015/16. No se puede comprobar si vale igual para el fútbol argentino de 1981 y 1997.
- Los totales por equipo son más confiables que el valor de cada tiro, donde a veces difiere bastante de StatsBomb.
- En la Ligue 1 hubo más goles que los esperados entre los tiros de xG muy bajo.
- StatsBomb no siempre registra la posición de todos los jugadores en el momento del tiro (la mediana es de 9 rivales), y eso afecta el conteo de rivales.
- La posición del arquero falta en 32 de los 37.481 tiros. No faltan datos en los Superclásicos.

## Cómo reproducirlo

Se hizo con Python 3.14 en Windows. La descarga ocupa unos 4,3 GB y está fijada a una versión concreta de los datos.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONUTF8 = 1

python src/01_descargar.py
python src/02_armar_tiros.py
python src/03_validacion_cruzada.py
python src/04_evaluar_ligue1.py
python src/05_grafico_calibracion.py
python src/06_superclasicos.py
python src/07_piezas_redes.py
```

`07_piezas_redes.py` calcula los tramos de 1981 y dibuja las dos piezas para redes. Usa fuentes que vienen con Windows (Impact, Bahnschrift y Segoe UI), así que en otro sistema hay que instalarlas o cambiarlas en el script.

`04_evaluar_ligue1.py` no corre si ya existe `resultados/metricas_ligue1.csv`, para que la Ligue 1 se evalúe una sola vez. Ese archivo viene en el repo: para reproducir todo en una copia nueva hay que borrarlo antes de empezar.

Los resultados quedan en [`resultados/`](resultados/). Los datos descargados, las tablas de tiros (`datos/`) y el detalle tiro por tiro de los Superclásicos (`resultados/superclasicos_tiros.csv`) se generan al correr los scripts y no están en el repo, porque StatsBomb no permite redistribuirlos.

## Atribución y uso de los datos

Los datos son propiedad de **StatsBomb** y se usan bajo su [acuerdo de uso público](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf), que no permite redistribuirlos ni explotarlos comercialmente, tampoco los análisis derivados. Quien quiera los datos debe obtenerlos del [repositorio oficial](https://github.com/statsbomb/open-data).

El análisis y las conclusiones son propios y no representan la opinión de StatsBomb. El logo pertenece a StatsBomb y se usa para acreditar la fuente, como pide el acuerdo.

## Licencia

El código de [`src/`](src/) se distribuye bajo la [licencia MIT](LICENSE).

La licencia **no** cubre los datos ni el logo de StatsBomb, ni lo que se obtuvo a partir de esos datos: el modelo entrenado, las tablas y los gráficos de `resultados/`. Para todo eso rige el [acuerdo de uso de StatsBomb](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf), que entre otras cosas prohíbe el uso comercial.
