# %% [md] Introducción a la minería de datos
# %% [md] ## 1. Los datos: tickets simulados de una cadena de abarrotes
# %% datos
import pathlib
import numpy as np
import pandas as pd
ruta = pathlib.Path("../../datos/tickets_abarrotes.csv")
URL = ("https://raw.githubusercontent.com/djimenezapp/mineriadatos-Lab-MX/"
       "main/datos/tickets_abarrotes.csv")
ventas = pd.read_csv(ruta if ruta.exists() else URL, parse_dates=["fecha"])
print(ventas[["ticket", "fecha", "hora", "sucursal", "producto", "precio", "cantidad"]]
      .head(4).to_string(index=False))
print(f"{len(ventas)} renglones, {ventas.ticket.nunique()} tickets, "
      f"{ventas['producto'].nunique()} productos")
# %% [md] ## 2. Transformar: de renglones a tickets
# %% tickets
ventas["importe"] = ventas.precio * ventas.cantidad
tickets = ventas.groupby("ticket").agg(
    fecha=("fecha", "first"), hora=("hora", "first"), sucursal=("sucursal", "first"),
    pago=("pago", "first"), productos=("producto", "size"), importe=("importe", "sum"))
tickets["finde"] = tickets.fecha.dt.dayofweek >= 5
print(tickets[["productos", "importe"]].describe().round(1).to_string())
# %% [md] ## 3. Caracterización y discriminación
# %% descripcion
grupos = ventas.merge(tickets["finde"], left_on="ticket", right_index=True)
por_grupo = grupos.groupby(["producto", "finde"]).ticket.nunique().unstack()
pct = 100 * por_grupo / tickets.finde.value_counts()
pct.columns = ["entre semana", "fin de semana"]
pct["razón"] = pct["fin de semana"] / pct["entre semana"]
print(pct.sort_values("razón", ascending=False).iloc[[0, 1, 2, -2, -1]].round(2).to_string())
# %% [md] ## 4. Asociación
# %% asociacion
canasta = pd.crosstab(ventas.ticket, ventas["producto"]).astype(bool)
a, b = canasta["carbón"], canasta["bistec"]
print(f"soporte   = P(carbón y bistec)  = {(a & b).mean():.3f}")
print(f"confianza = P(bistec | carbón)  = {b[a].mean():.3f}")
print(f"base      = P(bistec)           = {b.mean():.3f}")
print(f"lift      = confianza / base    = {b[a].mean() / b.mean():.2f}")
# %% [md] ## 5. Clasificación
# %% clasificacion
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split
X = tickets[["importe", "productos", "hora"]]
y = tickets.pago
Xe, Xp, ye, yp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=1)
arbol = DecisionTreeClassifier(max_depth=1, random_state=1).fit(Xe, ye)
print(export_text(arbol, feature_names=list(X.columns)))
print(f"Exactitud en prueba: {arbol.score(Xp, yp):.3f}   "
      f"clase mayoritaria: {(yp == ye.mode()[0]).mean():.3f}")
# %% [md] ## 6. Agrupamiento
# %% agrupamiento
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
Z = StandardScaler().fit_transform(np.c_[np.log(tickets.importe), tickets.hora])
tickets["grupo"] = KMeans(3, n_init=10, random_state=1).fit_predict(Z)
print(tickets.groupby("grupo").agg(tickets=("hora", "size"), hora=("hora", "mean"),
      importe=("importe", "median"), productos=("productos", "mean")).round(1).to_string())
# %% [md] ## 7. Valores atípicos
# %% atipicos
tickets["piezas"] = ventas.groupby("ticket").cantidad.sum()
def limite_superior(x):                      # cerca externa de Tukey en escala logarítmica
    q1, q3 = np.log(x).quantile([0.25, 0.75])
    return np.exp(q3 + 3 * (q3 - q1))
for col in ["importe", "piezas"]:
    lim = limite_superior(tickets[col])
    print(f"{col}: límite = {lim:,.0f}, tickets por encima = {(tickets[col] > lim).sum()}")
tickets["piezas_por_producto"] = tickets.piezas / tickets.productos
print(tickets.piezas_por_producto.describe()[["50%", "75%", "max"]].round(2).to_dict())
raros = tickets[tickets.piezas_por_producto > 5]
print(f"Tickets con más de 5 piezas por producto: {len(raros)}")
print(raros.nlargest(3, "piezas")[["productos", "piezas", "importe"]].to_string())
# %% [md] ## 8. Patrones por azar
# %% azar
from scipy.stats import chi2
rng = np.random.default_rng(7)
n, m = 1000, 100
R = (rng.random((n, m)) < 0.2).astype(float)     # 100 productos independientes
p = R.mean(axis=0)
i, j = np.triu_indices(m, 1)
obs = (R.T @ R)[i, j] / n
est = n * (obs - p[i] * p[j]) ** 2 / (p[i] * p[j] * (1 - p[i]) * (1 - p[j]))
valores_p = chi2.sf(est, 1)
print(f"Pares probados: {len(est)}")
print(f"'Significativos' con p < 0.05: {(valores_p < 0.05).sum()}")
print(f"Con corrección de Bonferroni (p < 0.05/{len(est)}): {(valores_p < 0.05 / len(est)).sum()}")
# %% [md] ## Ejercicio
Repita la caracterización comparando la sucursal Coyoacán con el resto. ¿Qué productos se distinguen? ¿Las diferencias podrían deberse al azar?
