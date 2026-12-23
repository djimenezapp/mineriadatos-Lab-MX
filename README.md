# Minería de Datos con Python

**Patrones, reglas, grupos y datos complejos: algoritmos, código y casos**

Daniel Jiménez Alcantar · Versión 0.2 · Diciembre de 2026

Cada capítulo combina explicación conceptual, ejemplos resueltos a mano, algoritmos programados desde cero, interpretación de resultados y ejercicios.

- [Libro completo en PDF](pdf/Mineria_de_Datos_con_Python.pdf)
- [Respuestas de los ejercicios a mano](pdf/Respuestas_ejercicios.pdf)

## Contenido

| Cap. | Tema | Apuntes | Notebook |
|---|---|---|---|
| | **Parte I. Fundamentos** | | |
| 1 | Introducción a la minería de datos | [PDF](pdf/Capitulo_01_Introduccion_a_la_mineria_de_datos.pdf) | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/mineriadatos-Lab-MX/blob/main/notebooks/01_introduccion_a_la_mineria_de_datos.ipynb) |
| 2 | Preparar los datos para la minería | [PDF](pdf/Capitulo_02_Preparar_los_datos_para_la_mineria.pdf) | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/mineriadatos-Lab-MX/blob/main/notebooks/02_preparar_los_datos_para_la_mineria.ipynb) |
| 3 | Bodegas de datos y análisis OLAP | [PDF](pdf/Capitulo_03_Bodegas_de_datos_y_analisis_OLAP.pdf) | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/mineriadatos-Lab-MX/blob/main/notebooks/03_bodegas_de_datos_y_analisis_olap.ipynb) |
| 4 | Cómputo de cubos y generalización de datos | [PDF](pdf/Capitulo_04_Computo_de_cubos_y_generalizacion_de_datos.pdf) | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/mineriadatos-Lab-MX/blob/main/notebooks/04_computo_de_cubos_y_generalizacion_de_datos.ipynb) |
| | **Parte II. Patrones frecuentes y asociación** | | |
| 5 | Conjuntos frecuentes y el algoritmo Apriori | [PDF](pdf/Capitulo_05_Conjuntos_frecuentes_y_el_algoritmo_Apriori.pdf) | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/mineriadatos-Lab-MX/blob/main/notebooks/05_conjuntos_frecuentes_y_el_algoritmo_apriori.ipynb) |
| 6 | FP-growth, Eclat y conjuntos cerrados | [PDF](pdf/Capitulo_06_FP_growth_Eclat_y_conjuntos_cerrados.pdf) | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/mineriadatos-Lab-MX/blob/main/notebooks/06_fp_growth_eclat_y_conjuntos_cerrados.ipynb) |
| 7 | Evaluación de reglas: medidas de interés y significancia | [PDF](pdf/Capitulo_07_Evaluacion_de_reglas_medidas_de_interes_y_significancia.pdf) | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/mineriadatos-Lab-MX/blob/main/notebooks/07_evaluacion_de_reglas_medidas_de_interes_y_significancia.ipynb) |
| 8 | Patrones multinivel, cuantitativos y con restricciones | [PDF](pdf/Capitulo_08_Patrones_multinivel_cuantitativos_y_con_restricciones.pdf) | [Abrir en Colab](https://colab.research.google.com/github/djimenezapp/mineriadatos-Lab-MX/blob/main/notebooks/08_patrones_multinivel_cuantitativos_y_con_restricciones.ipynb) |
| | **Parte III. Clasificación y predicción** | | |
| 9 | Árboles de decisión y su escalamiento | En plan | |
| 10 | Clasificación bayesiana y redes bayesianas | En plan | |
| 11 | Clasificación por reglas y clasificación asociativa | En plan | |
| 12 | Redes neuronales y máquinas de soporte vectorial | En plan | |
| 13 | Vecinos más cercanos, otros métodos y predicción numérica | En plan | |
| 14 | Evaluación, ensambles y selección de modelos | En plan | |
| | **Parte IV. Agrupamiento y valores atípicos** | | |
| 15 | Disimilitud y métodos de partición | En plan | |
| 16 | Métodos jerárquicos y basados en densidad | En plan | |
| 17 | Métodos de rejilla, probabilísticos y de alta dimensión | En plan | |
| 18 | Detección de valores atípicos | En plan | |
| | **Parte V. Datos complejos** | | |
| 19 | Flujos de datos | En plan | |
| 20 | Series de tiempo: tendencia y búsqueda por similitud | En plan | |
| 21 | Patrones secuenciales | En plan | |
| 22 | Secuencias biológicas y modelos de Markov | En plan | |
| 23 | Minería de grafos | En plan | |
| 24 | Redes sociales y análisis de enlaces | En plan | |
| 25 | Minería multirrelacional | En plan | |
| 26 | Datos espaciales, espacio-temporales y multimedia | En plan | |
| 27 | Minería de texto y de la web | En plan | |
| | **Parte VI. Aplicaciones y perspectivas** | | |
| 28 | Minería visual de datos | En plan | |
| 29 | Detección de intrusiones y minería de software | En plan | |
| 30 | Sistemas de recomendación | En plan | |
| 31 | Trayectorias RFID y minería en paralelo | En plan | |
| 32 | Aplicaciones, privacidad y tendencias | En plan | |

El mapa entre las fuentes y los capítulos está en [`docs/fuentes_y_mapa.md`](docs/fuentes_y_mapa.md).

## Datos

`datos/tickets_abarrotes.csv` contiene 4 000 tickets **simulados** con `codigo/generar_datos.py`. No corresponden a ninguna empresa real.

## Cómo reproducir

```bash
pip install -r requirements.txt
python codigo/generar_datos.py     # datos simulados
python codigo/build_nb.py          # ejecuta los capítulos y regenera listados y notebooks
python codigo/figs.py              # figuras
cd libro && latexmk -pdf main.tex  # compila el libro (pdfLaTeX)
```

En Overleaf basta con subir la carpeta `libro/` y compilar `main.tex`. La acción *Compilar libro* actualiza la carpeta `pdf/` con cada cambio en `libro/`.

## Libros de la colección

- [Ciencia de Datos con Python](https://github.com/djimenezapp/CienciaDatos-Lab-MX)
- [Machine Learning con Python](https://github.com/djimenezapp/MachineLearning-Lab-MX)
- [Series de Tiempo con Python](https://github.com/djimenezapp/SeriesTiempo-Lab-MX)

## Licencia

- **Texto, figuras y ejercicios:** [CC BY-NC-SA 4.0](LICENSE-CC-BY-NC-SA.md).
- **Código** (`codigo/`, `notebooks/` y los listados de `libro/codigo/`): [MIT](LICENSE).

## Cómo citar

> Jiménez Alcantar, D. (2026). *Minería de Datos con Python* (versión 0.2). https://github.com/djimenezapp/mineriadatos-Lab-MX
