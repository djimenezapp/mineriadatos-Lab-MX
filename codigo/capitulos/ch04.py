# %% [md] Cómputo de cubos y generalización de datos
# %% [md] ## 1. La tabla base
# %% datos
import pathlib
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
ruta = pathlib.Path("../../datos/tickets_abarrotes.csv")
URL = ("https://raw.githubusercontent.com/djimenezapp/mineriadatos-Lab-MX/"
       "main/datos/tickets_abarrotes.csv")
v = pd.read_csv(ruta if ruta.exists() else URL, parse_dates=["fecha"])
v["importe"] = v.precio * v.cantidad
g = v.groupby("ticket")
t = pd.DataFrame({
    "sucursal": g.sucursal.first(), "semana": g.fecha.first().dt.isocalendar().week.astype(int),
    "día": g.fecha.first().dt.dayofweek.map(dict(enumerate(["lu", "ma", "mi", "ju", "vi", "sá", "do"]))),
    "hora": g.hora.first(), "pago": g.pago.first(),
    "productos": g.size().clip(upper=8), "importe": g.importe.sum()})
dims = ["sucursal", "semana", "día", "hora", "pago", "productos"]
card = t[dims].nunique()
print(card.to_dict())
print(f"Celdas base posibles: {card.prod():,}   ocupadas: {len(t.groupby(dims)):,}")
print(f"Celdas posibles del cubo completo: {(card + 1).prod():,}")
# %% [md] ## 2. El cubo completo
# %% completo
filas = list(t[dims].itertuples(index=False, name=None))
def cubo_completo(filas, m):
    """Cuenta las 2^m generalizaciones de cada fila; '*' significa 'todos'."""
    cubo = defaultdict(int)
    mascaras = [set(c) for k in range(m + 1) for c in combinations(range(m), k)]
    for f in filas:
        for M in mascaras:
            cubo[tuple(f[i] if i in M else "*" for i in range(m))] += 1
    return cubo
cubo = cubo_completo(filas, len(dims))
print(f"Cuboides: {2 ** len(dims)}   celdas no vacías: {len(cubo):,}   filas de la tabla: {len(filas):,}")
print("Total:", cubo[("*",) * 6], "  Coyoacán, sábado:", cubo[("Coyoacán", "*", "sá", "*", "*", "*")])
print(f"Celdas con conteo de 1: {sum(c == 1 for c in cubo.values()) / len(cubo):.0%}")
# %% [md] ## 3. Agregar desde el padre más pequeño
# %% padres
tam = {c: len(t.groupby(list(c))) for k in range(1, 7) for c in combinations(dims, k)}
tam[()] = 1
desde_base = desde_padre = 0
for c in tam:
    if len(c) < 6:
        padres = [p for p in tam if len(p) == len(c) + 1 and set(c) < set(p)]
        desde_base += len(t)
        desde_padre += min(tam[p] for p in padres)
print(f"Filas leídas desde la tabla: {desde_base:,}   desde el menor padre: {desde_padre:,}   "
      f"({desde_base / desde_padre:.1f} veces menos)")
# %% [md] ## 4. BUC: cubos iceberg
# %% buc
def buc(filas, m, minsup):
    salida, revisadas = {}, [0]
    def recorrer(particion, celda, d0):
        salida[tuple(celda)] = len(particion)
        for d in range(d0, m):
            grupos = defaultdict(list)
            for f in particion:
                grupos[f[d]].append(f)
            for valor, sub in grupos.items():
                revisadas[0] += 1
                if len(sub) >= minsup:                    # poda: propiedad Apriori
                    celda[d] = valor
                    recorrer(sub, celda, d + 1)
                    celda[d] = "*"
    recorrer(filas, ["*"] * m, 0)
    return salida, revisadas[0]

ejemplo = [("Centro", "finde", "tarjeta"), ("Centro", "finde", "tarjeta"), ("Centro", "semana", "efectivo"),
           ("Coyoacán", "finde", "tarjeta"), ("Coyoacán", "semana", "efectivo")]
res, rev = buc(ejemplo, 3, 2)
print(f"Ejemplo: {len(cubo_completo(ejemplo, 3))} celdas en total, {rev} revisadas, {len(res)} con conteo >= 2")
for celda, n in res.items():
    print("  ", ", ".join(celda), ":", n)
# %% iceberg
print("minsup  celdas iceberg  revisadas  % del cubo  ¿correcto?")
for s in [2, 5, 20, 100]:
    ice, rev = buc(filas, 6, s)
    ok = ice == {c: n for c, n in cubo.items() if n >= s}
    print(f"{s:6d} {len(ice):15,d} {rev:10,d} {100 * len(ice) / len(cubo):10.1f}%  {ok}")
# %% orden
for nombre, orden in [("de mayor a menor cardinalidad", card.sort_values(ascending=False).index),
                      ("de menor a mayor cardinalidad", card.sort_values().index)]:
    fs = list(t[list(orden)].itertuples(index=False, name=None))
    print(f"{nombre}: {buc(fs, 6, 20)[1]:,} particiones revisadas")
# %% [md] ## 5. Celdas cerradas
# %% cerradas
no_cerradas = set()
for celda, n in cubo.items():
    for i in range(6):
        if celda[i] != "*":
            padre = celda[:i] + ("*",) + celda[i + 1:]
            if cubo[padre] == n:
                no_cerradas.add(padre)
print(f"Celdas: {len(cubo):,}   cerradas: {len(cubo) - len(no_cerradas):,} "
      f"({1 - len(no_cerradas) / len(cubo):.0%})")
# %% [md] ## 6. Iceberg con promedio: la cota de los k mayores
# %% promedio
importes = [f + (x,) for f, x in zip(filas, t.importe)]
def buc_promedio(filas, m, k, minimo, podar):
    salida, revisadas = {}, [0]
    def recorrer(part, celda, d0):
        val = [f[-1] for f in part]
        if sum(val) / len(val) >= minimo:
            salida[tuple(celda)] = sum(val) / len(val)
        for d in range(d0, m):
            grupos = defaultdict(list)
            for f in part:
                grupos[f[d]].append(f)
            for valor, sub in grupos.items():
                revisadas[0] += 1
                if len(sub) < k:
                    continue
                if podar and sum(sorted((f[-1] for f in sub), reverse=True)[:k]) / k < minimo:
                    continue
                celda[d] = valor
                recorrer(sub, celda, d + 1)
                celda[d] = "*"
    recorrer(filas, ["*"] * m, 0)
    return salida, revisadas[0]
A, ra = buc_promedio(importes, 6, 20, 600, podar=False)
B, rb = buc_promedio(importes, 6, 20, 600, podar=True)
print(f"Celdas con al menos 20 tickets e importe medio >= $600: {len(A)}")
print(f"Revisadas solo con el conteo: {ra:,}   con la cota de los 20 mayores: {rb:,}   ¿Igual? {A == B}")
# %% [md] ## 7. Fragmentos para muchas dimensiones
# %% fragmentos
rng = np.random.default_rng(4)
G = pd.DataFrame(rng.integers(0, 10, (5000, 60)), columns=[f"d{i}" for i in range(60)])
indice = {}
for a in range(0, 60, 3):                                  # 20 fragmentos de 3 dimensiones
    frag = list(G.columns[a:a + 3])
    for k in (1, 2, 3):
        for c in combinations(frag, k):
            for valores, filas_c in G.groupby(list(c)).indices.items():
                indice[(c, tuple(int(x) for x in np.atleast_1d(valores)))] = frozenset(filas_c.tolist())
print(f"Cuboides del cubo completo: 2^60 = {2 ** 60:.2e}   en los fragmentos: {20 * 7}")
print(f"Celdas guardadas: {len(indice):,}")
q = indice[(("d0", "d1"), (3, 7))] & indice[(("d30",), (5,))]
real = ((G.d0 == 3) & (G.d1 == 7) & (G.d30 == 5)).sum()
print(f"Consulta d0=3, d1=7, d30=5:  con fragmentos = {len(q)}, con la tabla = {real}")
# %% [md] ## 8. Exploración guiada por excepciones
# %% excepciones
dep = v.assign(día=v.fecha.dt.dayofweek.map(lambda x: "finde" if x >= 5 else "semana"))
O = dep.pivot_table(index="categoria", columns="día", values="ticket", aggfunc="nunique")
E = np.outer(O.sum(axis=1), O.sum()) / O.to_numpy().sum()
Z = (O - E) / np.sqrt(E)
r = pd.DataFrame({"observado": O["finde"], "esperado": E[:, 0].round(1), "residuo": Z["finde"].round(1)})
r = r.sort_values("residuo")
print(pd.concat([r.tail(3)[::-1], r.head(3)]).to_string())
# %% [md] ## 9. Inducción orientada a atributos
# %% induccion
ab = t.assign(día=t["día"].isin(["sá", "do"]).map({True: "finde", False: "semana"}),
              franja=pd.cut(t.hora, [0, 11, 16, 24], labels=["mañana", "tarde", "noche"]).astype(str))
ab["importe"] = pd.cut(ab.importe, [0, 150, 400, np.inf], labels=["bajo", "medio", "alto"]).astype(str)
ab = ab.drop(columns=["semana", "hora", "productos"])
rel = ab[ab.pago == "tarjeta"].groupby(["sucursal", "día", "franja", "importe"]).size()
print(f"{(ab.pago == 'tarjeta').sum()} tickets con tarjeta en {len(rel)} tuplas generalizadas")
rel2 = ab[ab.pago == "tarjeta"].groupby(["día", "importe"]).size()
print((100 * rel2 / rel2.sum()).round(1).unstack()[["bajo", "medio", "alto"]].to_string())
# %% pesos
n = pd.crosstab(ab.importe, ab.pago).loc[["bajo", "medio", "alto"]]
P = pd.DataFrame({"tarjeta": n.tarjeta, "efectivo": n.efectivo,
                  "peso t (tarjeta)": n.tarjeta / n.tarjeta.sum(), "peso d (tarjeta)": n.tarjeta / n.sum(axis=1)})
print(P.round(2).to_string())
# %% [md] ## Ejercicio
Pruebe BUC con las dimensiones ordenadas al azar y con `minsup = 100`. ¿Cuánto influye el orden cuando el umbral es alto?
