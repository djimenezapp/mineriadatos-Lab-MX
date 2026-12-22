"""Genera datos/tickets_abarrotes.csv: compras SIMULADAS de una cadena de abarrotes.

Cada ticket surge de una o dos «misiones de compra» (desayuno, comida, carne asada...)
más algunos productos al azar. Uso: python codigo/generar_datos.py
"""
import pathlib
import numpy as np
import pandas as pd

CATALOGO = [  # producto, categoría, departamento, precio
    ("leche entera", "leche", "lácteos", 28), ("leche deslactosada", "leche", "lácteos", 32),
    ("queso fresco", "queso", "lácteos", 65), ("queso oaxaca", "queso", "lácteos", 78),
    ("crema", "crema", "lácteos", 30),
    ("tortilla", "tortilla", "panadería y tortillería", 24), ("pan dulce", "pan", "panadería y tortillería", 36),
    ("bolillo", "pan", "panadería y tortillería", 15), ("pan de caja", "pan", "panadería y tortillería", 48),
    ("frijol", "granos", "despensa", 38), ("arroz", "granos", "despensa", 30),
    ("aceite", "aceite", "despensa", 45), ("azúcar", "azúcar", "despensa", 32),
    ("café", "café", "despensa", 95), ("atún", "enlatados", "despensa", 21),
    ("mayonesa", "aderezos", "despensa", 44),
    ("huevo", "huevo", "frescos", 52), ("bistec", "carne", "frescos", 190), ("chorizo", "carne", "frescos", 70),
    ("jitomate", "verdura", "frescos", 28), ("cebolla", "verdura", "frescos", 22),
    ("aguacate", "verdura", "frescos", 60), ("limón", "verdura", "frescos", 26),
    ("cerveza", "cerveza", "bebidas y botanas", 110), ("refresco", "refresco", "bebidas y botanas", 38),
    ("papas", "botana", "bebidas y botanas", 45), ("cacahuates", "botana", "bebidas y botanas", 30),
    ("pañales", "bebé", "hogar", 185), ("toallitas", "bebé", "hogar", 48),
    ("carbón", "carbón", "hogar", 60), ("detergente", "limpieza", "hogar", 58), ("suavizante", "limpieza", "hogar", 34),
]
MISIONES = {  # probabilidad de llevar cada producto dentro de la misión
    "desayuno": {"huevo": .55, "leche entera": .40, "leche deslactosada": .22, "pan dulce": .50, "café": .30,
                 "azúcar": .22, "frijol": .20, "chorizo": .15, "bolillo": .20},
    "comida": {"tortilla": .75, "frijol": .40, "arroz": .35, "jitomate": .45, "cebolla": .40, "queso fresco": .28,
               "crema": .22, "aceite": .18, "aguacate": .20, "bistec": .12, "refresco": .25},
    "carne asada": {"bistec": .80, "carbón": .65, "cerveza": .60, "tortilla": .70, "aguacate": .45, "limón": .40,
                    "cebolla": .45, "chorizo": .40, "queso oaxaca": .30, "refresco": .35},
    "reunión": {"cerveza": .55, "papas": .60, "cacahuates": .40, "refresco": .50, "limón": .30},
    "limpieza": {"detergente": .80, "suavizante": .55},
    "bebé": {"pañales": .80, "toallitas": .60, "leche entera": .25},
    "lunch": {"pan de caja": .65, "atún": .40, "mayonesa": .40, "queso oaxaca": .25, "jitomate": .20},
}
P_SEMANA = [.30, .33, .03, .07, .10, .06, .11]
P_FINDE = [.24, .24, .16, .16, .08, .06, .06]
SUCURSALES = ["Centro", "Lindavista", "Coyoacán"]


def generar(n=4000, semilla=2026):
    rng = np.random.default_rng(semilla)
    cat = pd.DataFrame(CATALOGO, columns=["producto", "categoria", "departamento", "precio"])
    nombres = list(MISIONES)
    fechas = pd.date_range("2026-03-02", periods=91)
    filas = []
    for t in range(1, n + 1):
        f = fechas[rng.integers(len(fechas))]
        finde = f.dayofweek >= 5
        k = 1 + (rng.random() < .35)
        mis = rng.choice(nombres, size=k, replace=False, p=P_FINDE if finde else P_SEMANA)
        media_hora = {"desayuno": 8.5, "comida": 13, "carne asada": 13, "reunión": 19}.get(mis[0], 16)
        hora = int(np.clip(rng.normal(media_hora, 2.2), 7, 21))
        canasta = {p for m in mis for p, q in MISIONES[m].items() if rng.random() < q}
        for p in cat.producto[rng.random(len(cat)) < .02]:
            canasta.add(p)
        if {"leche entera", "leche deslactosada"} <= canasta and rng.random() < .9:   # productos sustitutos
            canasta.discard("leche deslactosada" if rng.random() < .6 else "leche entera")
        if not canasta:
            canasta = {"refresco"}
        mayoreo = rng.random() < .003                       # compras atípicas, de mayoreo
        cant = {p: int(rng.integers(12, 40)) if mayoreo else int(1 + rng.poisson(.35)) for p in sorted(canasta)}
        total = sum(cant[p] * cat.set_index("producto").precio[p] for p in canasta)
        suc = rng.choice(SUCURSALES, p=[.45, .33, .22])
        z = -2.3 + .0065 * min(total, 900) + .6 * (suc == "Coyoacán")
        pago = "tarjeta" if rng.random() < 1 / (1 + np.exp(-z)) else "efectivo"
        for p in sorted(canasta):
            filas.append((t, f.date(), hora, suc, pago, p, cant[p]))
    df = pd.DataFrame(filas, columns=["ticket", "fecha", "hora", "sucursal", "pago", "producto", "cantidad"])
    df = df.merge(cat, on="producto", how="left").sort_values(["ticket", "producto"], ignore_index=True)
    return df[["ticket", "fecha", "hora", "sucursal", "pago", "producto", "categoria", "departamento", "precio", "cantidad"]]


if __name__ == "__main__":
    destino = pathlib.Path(__file__).resolve().parent.parent / "datos"
    destino.mkdir(exist_ok=True)
    df = generar()
    df.to_csv(destino / "tickets_abarrotes.csv", index=False)
    print(df.ticket.nunique(), "tickets,", len(df), "renglones")
