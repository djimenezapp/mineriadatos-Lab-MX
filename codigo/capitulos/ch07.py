# %% [md] Evaluación de reglas: medidas de interés y significancia
# %% [md] ## 1. Medidas de interés a partir de cuatro conteos
# %% medidas
import numpy as np
import pandas as pd
def medidas(n, a, b, ab):
    """n: tickets; a, b: tickets con A y con B; ab: tickets con ambos."""
    pa, pb, pab = a / n, b / n, ab / n
    conf = pab / pa
    return {"soporte": pab, "confianza": conf, "lift": conf / pb,
            "leverage": pab - pa * pb,
            "convicción": (1 - pb) / (1 - conf) if conf < 1 else np.inf,
            "chi2": n * (pab - pa * pb) ** 2 / (pa * pb * (1 - pa) * (1 - pb)),
            "coseno": pab / np.sqrt(pa * pb), "Kulc": (pab / pa + pab / pb) / 2,
            "RI": abs(pa - pb) / (pa + pb - pab)}
print(pd.Series(medidas(1000, 400, 700, 240)).round(3).to_string())
# %% [md] ## 2. Transacciones nulas
# %% nulas
filas = []
for n in [1_000, 10_000, 100_000]:
    r = medidas(n, 200, 200, 100)
    filas.append({"n": n, **{k: r[k] for k in ["lift", "chi2", "coseno", "Kulc"]}})
print(pd.DataFrame(filas).round(2).to_string(index=False))
# %% [md] ## 3. Las parejas de productos de la tienda
# %% parejas
import pathlib
from itertools import combinations
ruta = pathlib.Path("../../datos/tickets_abarrotes.csv")
URL = ("https://raw.githubusercontent.com/djimenezapp/mineriadatos-Lab-MX/"
       "main/datos/tickets_abarrotes.csv")
ventas = pd.read_csv(ruta if ruta.exists() else URL)
canasta = pd.crosstab(ventas.ticket, ventas["producto"]).astype(bool)

def tabla_parejas(M):
    n, X = len(M), M.to_numpy().astype(int)
    C, filas = X.T @ X, []
    for i, j in combinations(range(X.shape[1]), 2):
        if C[i, i] and C[j, j]:
            filas.append({"A": M.columns[i], "B": M.columns[j], "a": C[i, i], "b": C[j, j],
                          "ab": C[i, j], **medidas(n, C[i, i], C[j, j], C[i, j])})
    return pd.DataFrame(filas)

P = tabla_parejas(canasta)
cols = ["A", "B", "soporte", "lift", "chi2", "coseno", "Kulc", "RI"]
for orden in ["soporte", "lift", "Kulc"]:
    print(f"\nPrimeras 4 por {orden}")
    print(P.nlargest(4, orden)[cols].round(3).to_string(index=False))
# %% mito
par = P[(P.A == "cerveza") & (P.B == "pañales")]
print(par[["A", "B", "ab", "soporte", "lift", "chi2", "Kulc"]].round(3).to_string(index=False))
# %% [md] ## 4. La paradoja de Simpson
# %% simpson
s = pd.DataFrame({"sucursal": ["Centro", "Centro", "Coyoacán", "Coyoacán"],
                  "cupón": ["sí", "no", "sí", "no"],
                  "clientes": [20, 80, 80, 20], "café": [18, 64, 24, 4]})
s["confianza"] = s["café"] / s.clientes
print(s.to_string(index=False))
tot = s.groupby("cupón")[["clientes", "café"]].sum()
print((tot["café"] / tot.clientes).rename("confianza total").to_string())
# %% [md] ## 5. Significancia y comparaciones múltiples
# %% significancia
from scipy.stats import hypergeom
n = len(canasta)
P["p"] = hypergeom.sf(P.ab - 1, n, P.a, P.b)          # prueba exacta de Fisher, una cola
def benjamini_hochberg(p, q=0.05):
    orden = np.argsort(p)
    ok = np.asarray(p)[orden] <= q * np.arange(1, len(p) + 1) / len(p)
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    sel = np.zeros(len(p), bool)
    sel[orden[:k]] = True
    return sel
print(f"Parejas: {len(P)}")
print(f"p < 0.05 sin corregir:     {(P.p < 0.05).sum()}")
print(f"Benjamini-Hochberg (5 %):  {benjamini_hochberg(P.p.to_numpy()).sum()}")
print(f"Bonferroni (5 %):          {(P.p < 0.05 / len(P)).sum()}")
# %% permutacion
rng = np.random.default_rng(7)
maximos = []
for _ in range(200):
    Q = canasta.apply(lambda col: rng.permutation(col.to_numpy()))
    t = tabla_parejas(Q)
    maximos.append(t[t.soporte >= 0.01].lift.max())
umbral = np.quantile(maximos, 0.95)
frec = P[P.soporte >= 0.01]
print(f"Lift máximo por azar, percentil 95: {umbral:.2f}")
print(f"Parejas con soporte >= 1 %: {len(frec)};  con lift mayor que el umbral: {(frec.lift > umbral).sum()}")
# %% validacion
mitad = rng.permutation(n) < n // 2
E, V = tabla_parejas(canasta[mitad]), tabla_parejas(canasta[~mitad])
sel = E[E.soporte >= 0.01].nlargest(10, "lift")
res = sel[["A", "B", "lift"]].merge(V[["A", "B", "lift"]], on=["A", "B"],
                                    suffixes=(" exploración", " validación"))
print(res.round(2).to_string(index=False))
# %% [md] ## Ejercicio
Repita la validación con soporte mínimo de 0.2 %. ¿Qué pasa con el lift de las parejas elegidas al pasar a la mitad de validación?
