# %% [md] Bodegas de datos y análisis OLAP
# %% [md] ## 1. Construir un esquema de estrella
# %% estrella
import pathlib
import duckdb
import pandas as pd
ruta = pathlib.Path("../../datos/tickets_abarrotes.csv")
URL = ("https://raw.githubusercontent.com/djimenezapp/mineriadatos-Lab-MX/"
       "main/datos/tickets_abarrotes.csv")
v = pd.read_csv(ruta if ruta.exists() else URL, parse_dates=["fecha"])
db = duckdb.connect()
db.execute("""
CREATE TABLE dim_producto AS
  SELECT row_number() OVER (ORDER BY producto) AS id_producto, * FROM
  (SELECT DISTINCT producto, categoria, departamento, precio FROM v);
CREATE TABLE dim_sucursal AS
  SELECT row_number() OVER (ORDER BY sucursal) AS id_sucursal, sucursal FROM
  (SELECT DISTINCT sucursal FROM v);
CREATE TABLE dim_fecha AS
  SELECT DISTINCT CAST(strftime(fecha, '%Y%m%d') AS INT) AS id_fecha, fecha,
         month(fecha) AS mes, isodow(fecha) >= 6 AS finde FROM v;
CREATE TABLE hechos AS
  SELECT CAST(strftime(v.fecha, '%Y%m%d') AS INT) AS id_fecha, id_producto, id_sucursal,
         ticket, cantidad, cantidad * v.precio AS importe
  FROM v JOIN dim_producto USING (producto) JOIN dim_sucursal USING (sucursal);
""")
for tabla in ["hechos", "dim_producto", "dim_sucursal", "dim_fecha"]:
    print(f"{tabla:13s} {db.execute(f'SELECT count(*) FROM {tabla}').fetchone()[0]:6d} renglones")
# %% [md] ## 2. Operaciones OLAP
# %% rollup
print(db.execute("""
  SELECT coalesce(departamento, 'TODOS') AS departamento,
         coalesce(CAST(mes AS VARCHAR), 'todos') AS mes, sum(importe) AS importe
  FROM hechos JOIN dim_producto USING (id_producto) JOIN dim_fecha USING (id_fecha)
  WHERE departamento IN ('lácteos', 'hogar')
  GROUP BY ROLLUP (departamento, mes)
  ORDER BY departamento, mes""").df().to_string(index=False))
# %% operaciones
cubo = db.execute("""SELECT * FROM hechos JOIN dim_producto USING (id_producto)
                 JOIN dim_sucursal USING (id_sucursal) JOIN dim_fecha USING (id_fecha)""").df()
base = cubo.pivot_table(index="departamento", columns="sucursal", values="importe", aggfunc="sum")
print("Departamento por sucursal:\n" + base.to_string())
rebanada = cubo[cubo.mes == 4]                                       # slice: una dimensión
print("\nRebanada (abril), total:", rebanada.importe.sum())
dado = cubo[cubo.mes.isin([4, 5]) & (cubo.sucursal == "Centro") & cubo.finde]     # dice: varias
print("Dado (abril y mayo, Centro, fin de semana), total:", dado.importe.sum())
detalle = cubo[cubo.departamento == "hogar"].groupby("categoria").importe.sum()   # drill-down
print("Detalle de hogar:", detalle.to_dict())
# %% [md] ## 3. Medidas distributivas, algebraicas y holísticas
# %% medidas
tk = cubo.groupby(["sucursal", "ticket"]).importe.sum().reset_index()
r = tk.groupby("sucursal").importe.agg(["count", "sum", "mean", "median"])
print(r.round(1).to_string())
print(f"Media total: {tk.importe.mean():.1f}   suma de sumas / suma de conteos: "
      f"{r['sum'].sum() / r['count'].sum():.1f}   promedio de medias: {r['mean'].mean():.1f}")
print(f"Mediana total: {tk.importe.median():.1f}   promedio de medianas: {r['median'].mean():.1f}")
# %% doble
suma_mal = db.execute("""SELECT sum(n) FROM (SELECT id_producto, count(DISTINCT ticket) AS n
                     FROM hechos GROUP BY id_producto)""").fetchone()[0]
bien = db.execute("SELECT count(DISTINCT ticket) FROM hechos").fetchone()[0]
print(f"Suma de tickets por producto: {suma_mal}   tickets distintos: {bien}")
# %% [md] ## 4. Índice de mapa de bits
# %% bitmap
def mapa(columna):
    m = {}
    for i, valor in enumerate(columna):
        m[valor] = m.get(valor, 0) | (1 << i)
    return m
suc, dep = mapa(cubo.sucursal), mapa(cubo.departamento)
filas = suc["Coyoacán"] & (dep["hogar"] | dep["lácteos"])
print("Con mapas de bits:", filas.bit_count())
print("Con un filtro:    ", ((cubo.sucursal == "Coyoacán") & cubo.departamento.isin(["hogar", "lácteos"])).sum())
# %% [md] ## Ejercicio
Agregue la dimensión forma de pago al esquema y obtenga el importe por sucursal y forma de pago con `GROUP BY CUBE`.
