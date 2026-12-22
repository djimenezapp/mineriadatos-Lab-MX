# %% [md] FP-growth, Eclat y conjuntos cerrados
# %% [md] ## 1. Construir el árbol FP
# %% arbol
from collections import Counter, defaultdict
D = [{"tortilla", "frijol", "queso"}, {"tortilla", "frijol"}, {"pan", "café"},
     {"tortilla", "frijol", "queso", "pan"}, {"tortilla", "queso", "pan", "café"},
     {"frijol", "pan", "café"}]

class Nodo:
    def __init__(self, articulo, padre):
        self.articulo, self.padre = articulo, padre
        self.conteo, self.hijos = 0, {}

def construir(transacciones, minsup):
    """transacciones: lista de (artículos, multiplicidad)."""
    frec = Counter()
    for t, mult in transacciones:
        for x in t:
            frec[x] += mult
    frec = {x: s for x, s in frec.items() if s >= minsup}
    orden = {x: i for i, x in enumerate(sorted(frec, key=lambda x: (-frec[x], x)))}
    raiz, enlaces = Nodo(None, None), defaultdict(list)
    for t, mult in transacciones:
        nodo = raiz
        for x in sorted((x for x in t if x in orden), key=orden.get):
            if x not in nodo.hijos:
                nodo.hijos[x] = Nodo(x, nodo)
                enlaces[x].append(nodo.hijos[x])
            nodo = nodo.hijos[x]
            nodo.conteo += mult
    return raiz, enlaces, frec, orden

def imprimir(nodo, nivel=0):
    for h in nodo.hijos.values():
        print("   " * nivel + f"{h.articulo}:{h.conteo}")
        imprimir(h, nivel + 1)

raiz, enlaces, frec, orden = construir([(t, 1) for t in D], 2)
print("Orden:", ", ".join(f"{x}={frec[x]}" for x in orden))
imprimir(raiz)
# %% [md] ## 2. FP-growth
# %% fpgrowth
def base_condicional(nodos):
    base = []
    for nodo in nodos:
        camino, p = [], nodo.padre
        while p.articulo is not None:
            camino.append(p.articulo)
            p = p.padre
        base.append((camino[::-1], nodo.conteo))
    return base

def fpgrowth(transacciones, minsup, sufijo=(), F=None):
    F = {} if F is None else F
    _, enlaces, frec, orden = construir(transacciones, minsup)
    for x in sorted(orden, key=orden.get, reverse=True):
        patron = tuple(sorted((x,) + sufijo))
        F[patron] = frec[x]
        base = [(c, k) for c, k in base_condicional(enlaces[x]) if c]
        if base:
            fpgrowth(base, minsup, patron, F)
    return F

print("Base condicional de queso:")
for camino, k in base_condicional(enlaces["queso"]):
    print("  ", " > ".join(camino), ":", k)
F = fpgrowth([(t, 1) for t in D], 2)
print("Frecuentes con queso:", {"+".join(c): s for c, s in F.items() if "queso" in c})
print("Total de conjuntos frecuentes:", len(F))
# %% [md] ## 3. Eclat: formato vertical
# %% eclat
def eclat(D, minsup):
    tids = defaultdict(int)                  # cada lista de tickets es un entero de n bits
    for i, t in enumerate(D):
        for x in t:
            tids[x] |= 1 << i
    F = {}
    def extender(prefijo, lista):
        for i, (x, tx) in enumerate(lista):
            F[prefijo + (x,)] = tx.bit_count()
            nueva = [(y, tx & ty) for y, ty in lista[i + 1:]]
            nueva = [(y, tz) for y, tz in nueva if tz.bit_count() >= minsup]
            if nueva:
                extender(prefijo + (x,), nueva)
    extender((), [(x, t) for x, t in sorted(tids.items()) if t.bit_count() >= minsup])
    return F

print("¿Eclat y FP-growth coinciden?", eclat(D, 2) == F)
# %% [md] ## 4. Cerrados y maximales
# %% cerrados
def cerrados_maximales(F):
    no_cerrado, no_maximal = set(), set()
    for Z, s in F.items():
        for i in range(len(Z)):
            sub = Z[:i] + Z[i + 1:]
            if sub:
                no_maximal.add(sub)
                if F[sub] == s:
                    no_cerrado.add(sub)
    return ({Z: s for Z, s in F.items() if Z not in no_cerrado},
            {Z: s for Z, s in F.items() if Z not in no_maximal})

cerr, maxi = cerrados_maximales(F)
print(f"Frecuentes: {len(F)}   cerrados: {len(cerr)}   maximales: {len(maxi)}")
print("Cerrados: ", ", ".join(f"{'+'.join(c)}={s}" for c, s in cerr.items()))
print("Maximales:", ", ".join("+".join(c) for c in maxi))
# %% [md] ## 5. Comparación en los tickets de la tienda
# %% comparacion
import pathlib
import pandas as pd
ruta = pathlib.Path("../../datos/tickets_abarrotes.csv")
URL = ("https://raw.githubusercontent.com/djimenezapp/mineriadatos-Lab-MX/"
       "main/datos/tickets_abarrotes.csv")
ventas = pd.read_csv(ruta if ruta.exists() else URL)
T = [set(g) for _, g in ventas.groupby("ticket")["producto"]]
print("minsup  frecuentes  cerrados  maximales  ¿coinciden?")
for s in [0.02, 0.01, 0.005, 0.002]:
    E, G = eclat(T, s * len(T)), fpgrowth([(t, 1) for t in T], s * len(T))
    c, mx = cerrados_maximales(E)
    print(f"{s:6.3f} {len(E):11d} {len(c):9d} {len(mx):10d}  {E == G}")
# %% [md] ## 6. Datos densos: expedientes con muchos atributos
# %% densos
import numpy as np
rng = np.random.default_rng(6)
tipo = rng.integers(0, 3, 1500)                   # tres perfiles ocultos
base = rng.random((3, 16)) < 0.5                  # valor típico de 16 atributos por perfil
val = base[tipo] ^ (rng.random((1500, 16)) < 0.06)
val[:, 13:] = val[:, :3]                          # tres atributos redundantes
P = [{f"a{j:02d}={int(v)}" for j, v in enumerate(fila)} for fila in val]
print("minsup  frecuentes  cerrados  maximales")
for s in [0.5, 0.3, 0.2]:
    E = eclat(P, s * len(P))
    c, mx = cerrados_maximales(E)
    print(f"{s:6.2f} {len(E):11d} {len(c):9d} {len(mx):10d}")
# %% [md] ## 7. Tiempos (dependen del equipo)
# %% [nb]
import time
from itertools import combinations
def apriori(D, minsup):
    L = {c: s for c, s in Counter((x,) for t in D for x in t).items() if s >= minsup}
    F = dict(L)
    while L:
        Lk, C = sorted(L), []
        for i, a in enumerate(Lk):
            for b in Lk[i + 1:]:
                if a[:-1] != b[:-1]: break
                c = a + (b[-1],)
                if all(s in L for s in combinations(c, len(a))): C.append(c)
        L = {c: s for c in C if (s := sum(1 for t in D if t.issuperset(c))) >= minsup}
        F.update(L)
    return F
for s in [0.02, 0.01, 0.005]:
    for nombre, f in [("Apriori", lambda: apriori(T, s * len(T))), ("FP-growth", lambda: fpgrowth([(t, 1) for t in T], s * len(T))), ("Eclat", lambda: eclat(T, s * len(T)))]:
        t0 = time.perf_counter(); f(); print(f"minsup={s:.3f} {nombre:10s} {time.perf_counter() - t0:.3f} s")
# %% [md] ## Ejercicio
Mida el tiempo de los tres algoritmos con los datos densos y `minsup = 0.3`. ¿Cuál conviene?
