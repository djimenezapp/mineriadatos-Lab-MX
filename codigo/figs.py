"""Genera las figuras del libro en libro/figuras/.  Uso: python codigo/figs.py"""
import pathlib, sys, time
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RAIZ = pathlib.Path(__file__).resolve().parent.parent
OUT = RAIZ / "libro" / "figuras"
OUT.mkdir(parents=True, exist_ok=True)
PET, ACE, AMB, CLA = "#0F4C5C", "#5E8196", "#C8893A", "#E8F1F2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

def guardar(fig, nombre):
    fig.savefig(OUT / f"{nombre}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)

def celdas(num):
    """Lee las celdas de un capítulo para reutilizar sus funciones."""
    txt = (RAIZ / "codigo" / "capitulos" / f"ch{num}.py").read_text(encoding="utf-8")
    partes = txt.split("# %% ")
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1] for p in partes[1:] if "\n" in p}

ventas = pd.read_csv(RAIZ / "datos" / "tickets_abarrotes.csv")
canasta = pd.crosstab(ventas.ticket, ventas["producto"]).astype(bool)
T = [set(g) for _, g in ventas.groupby("ticket")["producto"]]
n = len(T)

# ---------- portada: red de productos con lift alto (posiciones por resortes)
X = canasta.to_numpy().astype(float); C = X.T @ X; p = np.diag(C) / n
L = C / n / np.outer(p, p); np.fill_diagonal(L, 0)
pares = [(i, j) for i, j in combinations(range(len(p)), 2) if L[i, j] > 1.5 and C[i, j] / n >= .012]
depto = ventas.drop_duplicates("producto").set_index("producto").departamento
orden = sorted(range(len(p)), key=lambda i: (depto[canasta.columns[i]], -p[i]))
grupos = [depto[canasta.columns[i]] for i in orden]
ang, a0 = {}, 0.0                                   # productos en círculo, agrupados por departamento
for k, i in enumerate(orden):
    a0 += 1.0 + (1.0 if k and grupos[k] != grupos[k - 1] else 0)
    ang[i] = a0
tot = a0 + 1.0
pos = np.array([[np.cos(2 * np.pi * ang[i] / tot), np.sin(2 * np.pi * ang[i] / tot)] for i in range(len(p))])
fig, ax = plt.subplots(figsize=(7.2, 7.2))
u = np.linspace(0, 1, 40)[:, None]
for i, j in sorted(pares, key=lambda q: L[q]):
    c = (1 - u) ** 2 * pos[i] + 2 * u * (1 - u) * .15 * (pos[i] + pos[j]) + u ** 2 * pos[j]
    ax.plot(*c.T, color=AMB if L[i, j] > 3 else ACE, lw=.5 + .45 * min(L[i, j], 6), alpha=.8 if L[i, j] > 3 else .4, zorder=1)
ax.scatter(*pos.T, s=1300 * p + 30, color=PET, zorder=2, edgecolor="white", lw=1.2)
for i, (x, y) in enumerate(pos):
    g = np.degrees(np.arctan2(y, x)); der = x >= 0
    ax.text(1.09 * x, 1.09 * y, canasta.columns[i], rotation=g if der else g + 180, rotation_mode="anchor",
            ha="left" if der else "right", va="center", fontsize=9.5, color="#333")
ax.set_aspect("equal"); ax.set_xlim(-1.42, 1.42); ax.set_ylim(-1.42, 1.42)
ax.axis("off")
guardar(fig, "portada")

# ---------- f01_kdd
fig, ax = plt.subplots(figsize=(9.6, 2.9))
pasos = ["Fuentes\nde datos", "Selección e\nintegración", "Limpieza y\ntransformación", "Minería\nde datos",
         "Evaluación\nde patrones", "Conocimiento\ny decisión"]
prod = ["", "datos\nobjetivo", "datos\npreparados", "patrones", "patrones\nválidos", ""]
for i, t in enumerate(pasos):
    x = i * 1.75
    act = i == 3
    ax.add_patch(FancyBboxPatch((x, .9), 1.3, .85, boxstyle="round,pad=.03,rounding_size=.08",
                                fc=AMB if act else (PET if i in (0, 5) else CLA), ec=PET if not act else AMB, lw=1.1))
    ax.text(x + .65, 1.325, t, ha="center", va="center", fontsize=7.6, weight="bold",
            color="white" if act or i in (0, 5) else PET)
    if i:
        ax.annotate("", (x - .04, 1.32), (x - .41, 1.32), arrowprops=dict(arrowstyle="-|>", color=PET, lw=1.4))
    if prod[i]:
        ax.text(x + .65, 2.1, prod[i], ha="center", va="center", fontsize=8, color=ACE, style="italic")
ax.annotate("", (1.9, .82), (7.6, .82), arrowprops=dict(arrowstyle="-|>", color=ACE, lw=1.1, ls="--",
            connectionstyle="arc3,rad=-.13"))
ax.text(4.75, .17, "se regresa cuantas veces haga falta", ha="center", fontsize=8.3, color=ACE)
ax.set_xlim(-.1, 10.2); ax.set_ylim(0, 2.45); ax.axis("off")
guardar(fig, "f01_kdd")

# ---------- f05_reticula: espacio de búsqueda y poda (umbral de 3 tickets)
nombres = ["C", "F", "P", "Q", "T"]          # café, frijol, pan, queso, tortilla
D = ["FQT", "FT", "CP", "FPQT", "CPQT", "CFP"]
sop = lambda s: sum(set(s) <= set(t) for t in D)
fig, ax = plt.subplots(figsize=(8.6, 5.0))
P = {}
for k in range(0, 6):
    fila = ["".join(c) for c in combinations(nombres, k)]
    for i, s in enumerate(fila):
        P[s] = ((i - (len(fila) - 1) / 2) * (1.0 if k in (2, 3) else 1.5), -k)
frec = {s for s in P if sop(s) >= 3} | {""}
gen = {s for s in P if len(s) <= 2}
for s in P:
    for u in P:
        if len(u) == len(s) + 1 and set(s) <= set(u):
            ok = u in frec
            ax.plot([P[s][0], P[u][0]], [P[s][1], P[u][1]], color=PET if ok else "#C9D2D6", lw=1.3 if ok else .6, zorder=1)
for s, (x, y) in P.items():
    if s in frec: fc, ec, tc = PET, PET, "white"
    elif s in gen: fc, ec, tc = "white", AMB, AMB
    else: fc, ec, tc = "#F1F3F4", "#C9D2D6", "#8A979D"
    ax.text(x, y, (s or "∅") + (f"\n{sop(s)}" if s in gen and s else ""), ha="center", va="center", fontsize=8.5, color=tc,
            weight="bold", zorder=3, bbox=dict(boxstyle="round,pad=.32", fc=fc, ec=ec, lw=1.1))
for x, c, e, t in [(-4.6, PET, PET, "frecuente"), (-1.6, "white", AMB, "contado, no frecuente"), (2.3, "#F1F3F4", "#C9D2D6", "nunca se cuenta")]:
    ax.scatter(x, -5.75, marker="s", s=90, color=c, edgecolor=e); ax.text(x + .22, -5.75, t, va="center", fontsize=9)
ax.set_ylim(-6.0, .4); ax.axis("off")
guardar(fig, "f05_reticula")

# ---------- f06_arbol
amb = {}
c6 = celdas("06"); exec(c6["arbol"].replace("imprimir(raiz)", ""), amb)
raiz = amb["raiz"]; xy = {}; cont = [0]
def ubicar(nodo, prof=0):
    if not nodo.hijos:
        xy[id(nodo)] = (cont[0], -prof); cont[0] += 1
    else:
        for h in nodo.hijos.values(): ubicar(h, prof + 1)
        xy[id(nodo)] = (np.mean([xy[id(h)][0] for h in nodo.hijos.values()]), -prof)
ubicar(raiz)
fig, ax = plt.subplots(figsize=(7.4, 4.2))
def dibujar(nodo):
    x, y = xy[id(nodo)]
    for h in nodo.hijos.values():
        ax.plot([x, xy[id(h)][0]], [y, xy[id(h)][1]], color=ACE, lw=1.2, zorder=1); dibujar(h)
    q = nodo.articulo == "queso"
    ax.text(x, y, "raíz" if nodo.articulo is None else f"{nodo.articulo}: {nodo.conteo}", ha="center", va="center",
            fontsize=9.5, weight="bold", color="white" if not q else "white", zorder=3,
            bbox=dict(boxstyle="round,pad=.35", fc=ACE if nodo.articulo is None else (AMB if q else PET), ec="none"))
dibujar(raiz)
qs = sorted(xy[id(k)] for k in amb["enlaces"]["queso"])
for a, b in zip(qs, qs[1:]):
    ax.annotate("", (b[0] - .28, b[1] + .0), (a[0] + .28, a[1]), zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=AMB, ls="--", lw=1.1, connectionstyle="arc3,rad=.25"))
ax.set_ylim(-5.5, .4); ax.set_xlim(-.6, cont[0] - .4); ax.axis("off")
guardar(fig, "f06_arbol")

# ---------- f06_tiempos
exec(c6["fpgrowth"].split('print("Base')[0] + c6["eclat"].split('print("¿')[0], amb)
nb = "\n".join(l for l in c6["[nb]"].split("for s in [0.02")[0].splitlines())
exec(nb, amb)
S = [.03, .02, .01, .005, .003]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for nom, f, c, m in [("Apriori", amb["apriori"], AMB, "o"),
                     ("FP-growth", lambda T, s: amb["fpgrowth"]([(t, 1) for t in T], s), PET, "s"),
                     ("Eclat (bits)", amb["eclat"], ACE, "^")]:
    ts = []
    for s in S:
        rep = []
        for _ in range(3):
            t0 = time.perf_counter(); f(T, s * n); rep.append(time.perf_counter() - t0)
        ts.append(min(rep))
    print(nom, [round(t, 3) for t in ts])
    ax.plot(range(len(S)), ts, color=c, marker=m, lw=1.8)
    ax.annotate(nom, (len(S) - 1, ts[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=c, weight="bold")
ax.set_yscale("log"); ax.set_xticks(range(len(S)), [f"{100*s:g} %" for s in S]); ax.set_xlim(-.2, len(S) + .3)
ax.set_xlabel("Soporte mínimo"); ax.set_ylabel("Tiempo (s, escala log)"); ax.grid(axis="y", color="#E3E8EA", lw=.7)
guardar(fig, "f06_tiempos")

# ---------- f07_permutacion
rng = np.random.default_rng(7); mx = []
B = canasta.to_numpy().astype(float)
iu = np.triu_indices(B.shape[1], 1)
def lifts(M):
    C = M.T @ M; q = np.diag(C); return (C * n / np.outer(q, q))[iu], C[iu] / n
for _ in range(200):
    l, s = lifts(np.column_stack([rng.permutation(B[:, j]) for j in range(B.shape[1])])); mx.append(l[s >= .01].max())
l, s = lifts(B); l = l[s >= .01]
fig, ax = plt.subplots(figsize=(6.8, 3.2))
ax.hist(l, bins=np.arange(0.3, 7.6, .2), color=PET, alpha=.9)
u = np.quantile(mx, .95)
ax.axvline(1, color=ACE, lw=1.2, ls=":"); ax.axvline(u, color=AMB, lw=1.8)
ym = ax.get_ylim()[1] * 1.15; ax.set_ylim(0, ym)
ax.text(u + .1, ym * .93, f"umbral por permutación = {u:.2f}", color=AMB, weight="bold", fontsize=9)
ax.text(.95, ym * .93, "lift = 1", color=ACE, ha="right", fontsize=9)
ax.set_xlabel("Lift de la pareja"); ax.set_ylabel("Número de parejas")
guardar(fig, "f07_permutacion")

# ---------- f08_jerarquia
fig, ax = plt.subplots(figsize=(8.4, 3.2))
sp = lambda col, v: 100 * ventas[ventas[col] == v].ticket.nunique() / n
nod = {("departamento", "frescos"): (3.5, 2), ("categoria", "huevo"): (.5, 1), ("categoria", "carne"): (2.6, 1),
       ("categoria", "verdura"): (6.2, 1), ("producto", "bistec"): (1.9, 0), ("producto", "chorizo"): (3.3, 0),
       ("producto", "jitomate"): (4.6, 0), ("producto", "cebolla"): (5.8, 0), ("producto", "aguacate"): (7.0, 0), ("producto", "limón"): (8.2, 0)}
def linea(a, b): ax.plot([nod[a][0], nod[b][0]], [nod[a][1], nod[b][1]], color=ACE, lw=1.1, zorder=1)
for c in ["huevo", "carne", "verdura"]: linea(("departamento", "frescos"), ("categoria", c))
for q in ["bistec", "chorizo"]: linea(("categoria", "carne"), ("producto", q))
for q in ["jitomate", "cebolla", "aguacate", "limón"]: linea(("categoria", "verdura"), ("producto", q))
for (col, v), (x, y) in nod.items():
    ax.text(x, y, f"{v}\n{sp(col, v):.1f} %", ha="center", va="center", fontsize=9, weight="bold", color="white", zorder=2,
            bbox=dict(boxstyle="round,pad=.35", fc={"departamento": AMB, "categoria": PET, "producto": ACE}[col], ec="none"))
for y, t in [(2, "Departamento"), (1, "Categoría"), (0, "Producto")]:
    ax.text(-1.9, y, t, va="center", fontsize=9, color="#555", style="italic")
ax.set_xlim(-2, 8.9); ax.set_ylim(-.5, 2.5); ax.axis("off")
guardar(fig, "f08_jerarquia")
