# %% [md] Conjuntos frecuentes y el algoritmo Apriori
# %% [md] ## 1. El ejemplo a mano: seis tickets
# %% ejemplo
from itertools import combinations
from collections import Counter
D = [{"tortilla", "frijol", "queso"}, {"tortilla", "frijol"}, {"pan", "café"},
     {"tortilla", "frijol", "queso", "pan"}, {"tortilla", "queso", "pan", "café"},
     {"frijol", "pan", "café"}]

def fuerza_bruta(D, minsup):
    articulos = sorted(set().union(*D))
    candidatos = [c for k in range(1, len(articulos) + 1) for c in combinations(articulos, k)]
    conteo = {c: sum(set(c) <= t for t in D) for c in candidatos}
    return len(candidatos), {c: s for c, s in conteo.items() if s >= minsup}

revisados, F = fuerza_bruta(D, 2)
print(f"Candidatos revisados: {revisados}   Conjuntos frecuentes: {len(F)}")
# %% [md] ## 2. Apriori desde cero
# %% apriori
def generar_candidatos(Lk, k):
    """Une conjuntos de tamaño k con el mismo prefijo y poda por la propiedad Apriori."""
    Lk, anteriores, C = sorted(Lk), set(Lk), []
    for i, a in enumerate(Lk):
        for b in Lk[i + 1:]:
            if a[:-1] != b[:-1]:
                break
            c = a + (b[-1],)
            if all(s in anteriores for s in combinations(c, k)):
                C.append(c)
    return C

def apriori(D, minsup, detalle=False):
    conteo = Counter((x,) for t in D for x in t)
    L = {c: s for c, s in conteo.items() if s >= minsup}
    frecuentes, k, revisados = dict(L), 1, len(conteo)
    while L:
        if detalle:
            print(f"L{k}:", ", ".join(f"{'+'.join(c)}={s}" for c, s in sorted(L.items())))
        C = generar_candidatos(L, k)
        revisados += len(C)
        conteo = {c: sum(1 for t in D if t.issuperset(c)) for c in C}
        L = {c: s for c, s in conteo.items() if s >= minsup}
        frecuentes.update(L)
        k += 1
    return frecuentes, revisados

F2, revisados = apriori(D, 2, detalle=True)
print(f"Candidatos revisados: {revisados}   ¿Mismo resultado? {F2 == F}")
# %% [md] ## 3. Generación de reglas
# %% reglas
def generar_reglas(F, n, minconf):
    R = []
    for Z, s in F.items():
        for r in range(1, len(Z)):
            for A in combinations(Z, r):
                B = tuple(x for x in Z if x not in A)
                if s / F[A] >= minconf:
                    R.append((A, B, s / n, s / F[A], (s / F[A]) / (F[B] / n)))
    return sorted(R, key=lambda r: (-r[3], -r[4], r[0]))

print("regla                          soporte  confianza  lift")
for A, B, s, c, l in generar_reglas(F2, len(D), 0.75):
    print(f"{'+'.join(A) + ' → ' + '+'.join(B):30s} {s:7.2f} {c:10.2f} {l:5.2f}")
# %% [md] ## 4. Los tickets de la cadena de abarrotes
# %% tienda
import pathlib
import pandas as pd
ruta = pathlib.Path("../../datos/tickets_abarrotes.csv")
URL = ("https://raw.githubusercontent.com/djimenezapp/mineriadatos-Lab-MX/"
       "main/datos/tickets_abarrotes.csv")
ventas = pd.read_csv(ruta if ruta.exists() else URL)
T = [set(g) for _, g in ventas.groupby("ticket")["producto"]]
n, m = len(T), ventas["producto"].nunique()
print(f"n = {n} tickets, m = {m} productos, conjuntos posibles = {2**m - 1:,}")
print("minsup  candidatos  frecuentes  tamaño máx.")
for s in [0.05, 0.02, 0.01, 0.005]:
    F, rev = apriori(T, s * n)
    print(f"{s:6.3f} {rev:11d} {len(F):11d} {max(map(len, F)):12d}")
# %% reglas_tienda
F, _ = apriori(T, 0.02 * n)
reglas = generar_reglas(F, n, 0.60)
print(f"{len(reglas)} reglas con soporte >= 2 % y confianza >= 60 %. Las 8 de mayor lift:")
for A, B, s, c, l in sorted(reglas, key=lambda r: -r[4])[:8]:
    print(f"{' + '.join(A) + ' → ' + ' + '.join(B):38s} s={s:.3f}  c={c:.2f}  lift={l:.2f}")
# %% [md] ## 5. Comprobación con mlxtend
# %% mlxtend
from mlxtend.frequent_patterns import apriori as apriori_mx, association_rules
canasta = pd.crosstab(ventas.ticket, ventas["producto"]).astype(bool)
fx = apriori_mx(canasta, min_support=0.02, use_colnames=True)
rx = association_rules(fx, metric="confidence", min_threshold=0.60)
print(f"mlxtend: {len(fx)} conjuntos y {len(rx)} reglas;  nuestro código: {len(F)} y {len(reglas)}")
# %% [md] ## 6. Muestreo
# %% muestreo
import random
random.seed(5)
muestra = random.sample(T, 1000)
Fm, _ = apriori(muestra, 0.016 * len(muestra))    # umbral un poco menor: 1.6 %
real = set(F)
print(f"Frecuentes reales: {len(real)}   en la muestra: {len(Fm)}")
print(f"Recuperados: {len(real & set(Fm))}   perdidos: {len(real - set(Fm))}   "
      f"falsos por verificar: {len(set(Fm) - real)}")
# %% [md] ## Ejercicio
Cambie el umbral de la muestra a 2 % y a 1.2 %. ¿Cómo cambian los perdidos y los falsos?
