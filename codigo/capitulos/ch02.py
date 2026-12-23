# %% [md] Preparar los datos para la minería
# %% [md] ## 1. Tickets con problemas de captura (los errores se agregan a propósito)
# %% sucios
import pathlib
import numpy as np
import pandas as pd
ruta = pathlib.Path("../../datos/tickets_abarrotes.csv")
URL = ("https://raw.githubusercontent.com/djimenezapp/mineriadatos-Lab-MX/"
       "main/datos/tickets_abarrotes.csv")
ventas = pd.read_csv(ruta if ruta.exists() else URL, parse_dates=["fecha"])
rng = np.random.default_rng(2)
s = ventas[["ticket", "fecha", "sucursal", "producto", "precio", "cantidad"]].copy()
u = rng.random(len(s))
s.loc[u < 0.15, "producto"] = s["producto"].str.upper()              # MAYÚSCULAS
s.loc[(u >= 0.15) & (u < 0.30), "producto"] = s["producto"] + " "    # espacio al final
quitar = str.maketrans("áéíóúñ", "aeioun")
s.loc[(u >= 0.30) & (u < 0.45), "producto"] = s["producto"].str.translate(quitar)
s["precio"] = s.precio.astype(float).mask(rng.random(len(s)) < 0.04)  # precios faltantes
s = pd.concat([s, s.sample(300, random_state=2)], ignore_index=True)  # renglones repetidos
print(f"Renglones: {len(s)}   productos distintos: {s['producto'].nunique()} (en realidad son 32)")
print(f"Precios faltantes: {s.precio.isna().sum()}   repetidos exactos: {s.duplicated().sum()}")
# %% [md] ## 2. Limpieza
# %% limpieza
c = s.drop_duplicates().copy()
clave = lambda x: x.str.strip().str.lower().str.translate(quitar)
nombre = {clave(pd.Series([p]))[0]: p for p in ventas["producto"].unique()}   # catálogo
c["producto"] = clave(c["producto"]).map(nombre)
c["precio"] = c.precio.fillna(c.groupby("producto").precio.transform("median"))
print(f"Renglones: {len(c)}   productos: {c['producto'].nunique()}   "
      f"faltantes: {c.isna().sum().sum()}")
# %% efecto
from mlxtend.frequent_patterns import apriori, association_rules
def minar(df):
    M = pd.crosstab(df.ticket, df["producto"]).astype(bool)
    F = apriori(M, min_support=0.02, use_colnames=True)
    return F, association_rules(F, metric="confidence", min_threshold=0.6)
for titulo, df in [("sin limpiar", s), ("limpios", c), ("originales", ventas)]:
    F, R = minar(df)
    print(f"{titulo:12s} conjuntos frecuentes: {len(F):4d}   reglas: {len(R):3d}")
# %% [md] ## 3. Suavizado por intervalos
# %% suavizado
x = np.array([12, 15, 18, 22, 24, 29, 31, 35, 48])
partes = x.reshape(3, 3)
print("medias:   ", np.repeat(partes.mean(axis=1), 3))
print("fronteras:", np.where(partes - partes[:, [0]] <= partes[:, [2]] - partes,
                             partes[:, [0]], partes[:, [2]]).ravel())
# %% [md] ## 4. Redundancia
# %% redundancia
from scipy.stats import chi2_contingency
ventas["importe"] = ventas.precio * ventas.cantidad
t = ventas.groupby("ticket").agg(fecha=("fecha", "first"), hora=("hora", "first"),
        sucursal=("sucursal", "first"), pago=("pago", "first"),
        productos=("producto", "size"), piezas=("cantidad", "sum"), importe=("importe", "sum"))
t = t[t.piezas / t.productos <= 5]                    # sin compras de mayoreo (capítulo 1)
print(t[["productos", "piezas", "importe", "hora"]].corr().round(2).to_string())
tabla = pd.crosstab(t.sucursal, t.pago)
chi, p, gl, _ = chi2_contingency(tabla)
print(tabla.to_string())
print(f"chi2 = {chi:.1f}, grados de libertad = {gl}, p = {p:.1e}, "
      f"V de Cramér = {np.sqrt(chi / tabla.to_numpy().sum()):.2f}")
# %% [md] ## 5. Discretización supervisada por entropía
# %% entropia
def H(y):
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    return -(p * np.log2(p)).sum()

def mejor_corte(x, y):
    orden = np.argsort(x, kind="stable")
    x, y = np.asarray(x)[orden], np.asarray(y)[orden]
    mejor = (0.0, None)
    for i in np.flatnonzero(np.diff(x)) + 1:
        g = H(y) - (i * H(y[:i]) + (len(y) - i) * H(y[i:])) / len(y)
        if g > mejor[0]:
            mejor = (g, (x[i - 1] + x[i]) / 2)
    return mejor

g, corte = mejor_corte([80, 120, 200, 260, 310, 400, 520, 700], [0, 0, 0, 1, 0, 1, 1, 1])
print(f"Ejemplo a mano: corte = {corte}, ganancia = {g:.3f}")
y = (t.pago == "tarjeta").astype(int).to_numpy()
g, corte = mejor_corte(t.importe, y)
arriba = t.importe > corte
print(f"Tickets: corte = ${corte:.1f}, ganancia = {g:.3f}")
print(f"P(tarjeta | importe <= corte) = {y[~arriba].mean():.2f}   "
      f"P(tarjeta | importe > corte) = {y[arriba].mean():.2f}")
# %% [md] ## 6. Muestreo
# %% muestreo
t["grande"] = t.importe > 800                          # clase poco común
real = t.grande.mean()
simple, estrat = [], []
for i in range(500):
    simple.append(t.grande.sample(200, random_state=i).mean())
    estrat.append(t.groupby("grande").sample(frac=0.05, random_state=i).grande.mean())
print(f"Proporción real: {real:.4f} ({t.grande.sum()} de {len(t)})")
for nombre_m, v in [("simple", simple), ("estratificado", estrat)]:
    print(f"{nombre_m:14s} mínimo = {min(v):.4f}  máximo = {max(v):.4f}  desv. est. = {np.std(v):.4f}")
# %% [md] ## Ejercicio
Agregue otro error a los datos (por ejemplo, abreviaturas como «pan dlce») y corríjalo con `difflib.get_close_matches`.
