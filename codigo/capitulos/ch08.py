# %% [md] Patrones multinivel, cuantitativos y con restricciones
# %% [md] ## 1. Tickets y jerarquía de conceptos
# %% datos
import pathlib
from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
ruta = pathlib.Path("../../datos/tickets_abarrotes.csv")
URL = ("https://raw.githubusercontent.com/djimenezapp/mineriadatos-Lab-MX/"
       "main/datos/tickets_abarrotes.csv")
ventas = pd.read_csv(ruta if ruta.exists() else URL, parse_dates=["fecha"])

def eclat(D, minsup, podar=None):
    """Eclat del capítulo 6. podar(patrón) = True descarta el patrón y todo lo que lo extiende."""
    tids, F, visitados = defaultdict(int), {}, [0]
    for i, t in enumerate(D):
        for x in t:
            tids[x] |= 1 << i
    def extender(prefijo, lista):
        for i, (x, tx) in enumerate(lista):
            Z = prefijo + (x,)
            visitados[0] += 1
            if podar and podar(Z):
                continue
            F[Z] = tx.bit_count()
            extender(Z, [(y, tx & ty) for y, ty in lista[i + 1:] if (tx & ty).bit_count() >= minsup])
    extender((), [(x, t) for x, t in sorted(tids.items()) if t.bit_count() >= minsup])
    return F, visitados[0]

n = ventas.ticket.nunique()
niveles = {k: [set(g) for _, g in ventas.groupby("ticket")[k]]
           for k in ["departamento", "categoria", "producto"]}
print("nivel          artículos  frecuentes al 5 %  umbral reducido  frecuentes")
for (k, D), s in zip(niveles.items(), [0.10, 0.05, 0.02]):
    print(f"{k:14s} {ventas[k].nunique():9d} {len(eclat(D, 0.05 * n)[0]):18d} "
          f"{s:16.0%} {len(eclat(D, s * n)[0]):11d}")
# %% [md] ## 2. Reglas redundantes por la jerarquía
# %% redundancia
prod = pd.crosstab(ventas.ticket, ventas["producto"]).astype(bool)
cat = pd.crosstab(ventas.ticket, ventas.categoria).astype(bool)
padre = cat["carne"]
print(f"carne   → carbón   soporte={(padre & prod['carbón']).mean():.3f}  "
      f"confianza={prod['carbón'][padre].mean():.2f}")
for h in ["bistec", "chorizo"]:
    esperado = (padre & prod["carbón"]).mean() * prod[h].sum() / padre.sum()
    print(f"{h:7s} → carbón   soporte={(prod[h] & prod['carbón']).mean():.3f} "
          f"(esperado {esperado:.3f})  confianza={prod['carbón'][prod[h]].mean():.2f}")
# %% [md] ## 3. Reglas multidimensionales y cuantitativas
# %% cuantitativas
ventas["importe"] = ventas.precio * ventas.cantidad
t = ventas.groupby("ticket").agg(fecha=("fecha", "first"), hora=("hora", "first"),
        sucursal=("sucursal", "first"), pago=("pago", "first"), importe=("importe", "sum"))
print("Igual anchura:   ", pd.cut(t.importe, 4).value_counts(sort=False).tolist())
print("Igual frecuencia:", pd.qcut(t.importe, 4).value_counts(sort=False).tolist())
A = pd.DataFrame({
    "día": np.where(t.fecha.dt.dayofweek >= 5, "fin de semana", "entre semana"),
    "franja": pd.cut(t.hora, [0, 11, 16, 24], labels=["mañana", "tarde", "noche"]),
    "sucursal": t.sucursal, "pago": t.pago,
    "importe": pd.qcut(t.importe, 4, labels=["Q1", "Q2", "Q3", "Q4"])}, index=t.index)
registros = [{f"{c}={v}" for c, v in fila.items()} for fila in A.to_dict("records")]
F, _ = eclat(registros, 0.03 * n)
base = F[("pago=tarjeta",)] / n
print(f"P(pago=tarjeta) = {base:.2f}")
filas = []
for Z, s in F.items():
    if "pago=tarjeta" in Z and len(Z) > 1:
        ant = tuple(x for x in Z if x != "pago=tarjeta")
        filas.append((" y ".join(ant), s / n, s / F[ant], s / F[ant] / base))
R = pd.DataFrame(filas, columns=["antecedente", "soporte", "confianza", "lift"])
print(R.nlargest(5, "confianza").round(2).to_string(index=False))
# %% [md] ## 4. Restricciones que podan la búsqueda
# %% restricciones
D = niveles["producto"]
precio = ventas.drop_duplicates("producto").set_index("producto").precio.to_dict()
suma = lambda Z: sum(precio[x] for x in Z)
todo, v0 = eclat(D, 0.005 * n)
despues = {Z for Z in todo if suma(Z) <= 100}
dentro, v1 = eclat(D, 0.005 * n, podar=lambda Z: suma(Z) > 100)
print(f"Filtrar al final:  {v0} patrones visitados, {len(despues)} cumplen suma <= $100")
print(f"Podar al buscar:   {v1} patrones visitados, {len(dentro)} cumplen.  "
      f"¿Mismo resultado? {despues == set(dentro)}")
# %% convertible
def eclat_orden(D, minsup, orden, podar):
    """Extiende los patrones en el orden dado."""
    pos = {x: i for i, x in enumerate(orden)}
    F, v = eclat([{(pos[x], x) for x in t} for t in D], minsup,
                 podar=lambda Z: podar([x for _, x in Z]))
    return {tuple(sorted(x for _, x in Z)) for Z in F}, v
media = lambda Z: suma(Z) / len(Z)
objetivo = {tuple(sorted(Z)) for Z in todo if media(Z) >= 80}
descendente = sorted(precio, key=precio.get, reverse=True)
for nombre, orden in [("alfabético", sorted(precio)), ("precio descendente", descendente)]:
    hallados, v = eclat_orden(D, 0.005 * n, orden, lambda Z: media(Z) < 80)
    print(f"Orden {nombre:18s}: {v:5d} visitados, encuentra {len(hallados)} de {len(objetivo)}")
# %% [md] ## 5. Patrones negativos y raros
# %% negativos
X = prod.to_numpy().astype(int)
C = X.T @ X
filas = []
for i, j in combinations(range(X.shape[1]), 2):
    si, sj = C[i, i] / n, C[j, j] / n
    if min(si, sj) >= 0.10:
        filas.append((prod.columns[i], prod.columns[j], C[i, j], n * si * sj, C[i, j] / (n * si * sj)))
N = pd.DataFrame(filas, columns=["A", "B", "observados", "esperados", "lift"])
print(N.nsmallest(3, "lift").round(2).to_string(index=False))
e, d = prod["leche entera"], prod["leche deslactosada"]
esp = n * e.mean() * d.mean()
print(f"leche entera y deslactosada: observados={(e & d).sum()}, esperados={esp:.1f}, "
      f"lift={(e & d).sum() / esp:.2f}")
# %% [md] ## Ejercicio
Use el orden de precio ascendente para la restricción `media(Z) <= 40`. ¿Se conserva el resultado completo?
