# Agentic PR Triage

[English](README.en.md) · [Memoria del proyecto](docs/memoria.md)

> Ordenar los pull requests abiertos por agentes de IA según su riesgo de cierre sin merge, para ayudar al equipo a decidir qué revisar primero.

## El problema

Los agentes de programación (GitHub Copilot, Claude Code, OpenAI Codex, Devin, Cursor, Jules) abren pull requests más rápido de lo que los equipos pueden revisarlos, y una parte importante acaba cerrada sin merge. Revisar pronto los PRs con más riesgo permite detectar problemas y pedir cambios mientras el autor aún tiene fresco el trabajo.

**El modelo ordena la cola de revisión por riesgo de rechazo**: el revisor sabe qué PRs mirar primero y el desarrollador sabe cómo de arriesgado es su PR comparado con los demás.

## Datos

- **Fuente:** [AIDev](https://huggingface.co/datasets/hao-li/AIDev) (v5, hasta el 31/03/2026), subconjunto curado de repos con más de 100 estrellas. Seis tablas: PRs, repos, revisiones, comentarios, eventos y ficheros de cada commit.
- **Filtrado.** Conservamos PRs resueltos con detalle de commits, actor de merge o cierre conocido y alguna revisión o comentario humano. Un PR mergeado por su propio autor se conserva si hubo al menos una revisión.
- **Resultado:** 140.150 PRs; el 29 % se cerró sin merge.
- **Split temporal:** train, 112.120 PRs hasta el 8/3/2026; test, 28.030 PRs del 8 al 31 de marzo.
- **13 variables de entrada.** Agente, tipo de tarea (deducido del título para los datos históricos), lenguaje, licencia y estrellas del repo, número de ficheros, líneas añadidas y borradas, longitud de la descripción y proporción de ficheros de test, nuevos, renombrados y borrados. Los recuentos históricos de tamaño pueden incluir cambios posteriores a la apertura.

## Target y métrica

- **Target:** 1 = PR cerrado sin merge, 0 = PR mergeado.
- **Métrica.** Usamos ROC-AUC para medir si los PRs que acabaron cerrados sin merge tienden a recibir mayor puntuación de riesgo, sin fijar un umbral.
- **Validación.** Dentro de train, agrupamos `GroupKFold` por repositorio (cinco folds). Los repositorios del fold de validación quedan separados de los que se usan para entrenar ese fold.

## Resultados

Cinco modelos, cada uno en un Pipeline con su preprocesado y ajustado con `GridSearchCV`:

| Modelo | AUC en validación cruzada |
|---|---|
| Random Forest | 0,657 |
| **LightGBM (modelo final)** | **0,656** |
| HistGradientBoosting | 0,654 |
| Regresión logística | 0,614 |
| Árbol de decisión | 0,605 |
| Baseline (`DummyClassifier`) | 0,500 |

Modelo final: **LightGBM**, que empata con el Random Forest, pero es más estable entre folds, más rápido y más ligero.

| Evaluación del modelo final | Resultado |
|---|---|
| AUC en validación cruzada (train completo, repos nuevos) | **0,661 ± 0,023** |
| AUC en test (marzo de 2026) | **0,700** |
| Rechazos encontrados revisando el 10 % de PRs con más riesgo | 23 % |
| Rechazos encontrados revisando el 20 % de PRs con más riesgo | 38 % |
| Rechazos encontrados revisando el 30 % de PRs con más riesgo | **50 %** |

**Revisando primero el 30 % de PRs con más riesgo, se encuentra la mitad de los rechazos** (ordenando al azar, el 30 %). Se toma 0,66 como estimación prudente del AUC: test es un único mes y sale algo más favorable.

## Insights

- **Importancia por permutación.** La mayor caída del ROC-AUC se produjo al desordenar las estrellas del repositorio. Entre las siguientes variables quedaron las líneas añadidas, el agente y las líneas borradas.
- **El agente importa:** Codex se rechaza un 43 %, frente al 25 % de Copilot, y Codex sigue siendo el más rechazado en casi todos los tipos de tarea.
- **El tipo de tarea importa:** el mantenimiento, la documentación y los refactors se rechazan un ~20 %; las funcionalidades nuevas y los arreglos, un ~30 %.
- **El techo lo ponen los datos:** modelos muy distintos llegan al mismo AUC, y afinar hiperparámetros no lo mueve. Lo más importante para decidir (la calidad del código, la opinión del revisor) no se conoce al abrir el PR.

## App

`app/app.py` (Streamlit): pegas la URL de un PR de GitHub y eliges el agente y el tipo de tarea. La app pide a la API de GitHub los datos del PR y del repo, construye las 13 features y devuelve el **percentil de riesgo de rechazo** del PR comparado con los 28.030 de test.

Un percentil 90 significa que alrededor del 90 % de los PRs de referencia obtuvo una puntuación de riesgo menor. La app muestra esa posición relativa porque las puntuaciones del modelo no están calibradas como probabilidades.

## Estructura del repo

```
agentic-pr-triage/
├── data/
│   ├── raw/          # Parquet de AIDev (no se suben: se descargan con 01_Datos)
│   ├── processed/    # tablas agregadas y unidas (no se suben)
│   ├── train/        # train_features.parquet (sí se sube)
│   └── test/         # test_features.parquet (sí se sube)
├── notebooks/        # 01 a 08: del dato en crudo a la evaluación
├── src/
│   ├── data_processing.py   # features de un PR nuevo y datos desde la API de GitHub
│   ├── training.py          # entrena y guarda el modelo final
│   └── evaluation.py        # AUC y rechazos encontrados en test
├── models/           # trained_model_1..5.pkl y final_model.pkl
├── app/app.py        # app de Streamlit
├── docs/memoria.md   # memoria del proyecto: decisiones y su porqué
└── requirements.txt
```

### Notebooks y equivalencia con el enunciado

| Enunciado | Notebooks del proyecto |
|---|---|
| `01_Fuentes` | `01_Datos` (descarga), `02_Procesamiento` (agregación a una fila por PR), `03_Unificacion` (unión de tablas) |
| `02_LimpiezaEDA` | `04_LimpiezaEDA` (filtrado, target y split), `05_EDA`, `06_Features` |
| `03_Entrenamiento_Evaluacion` | `07_Entrenamiento` (5 modelos, GridSearch, modelo final), `08_Evaluacion` (test) |

### Modelos guardados

| Fichero | Modelo |
|---|---|
| `trained_model_1.pkl` | Regresión logística |
| `trained_model_2.pkl` | Árbol de decisión |
| `trained_model_3.pkl` | Random Forest |
| `trained_model_4.pkl` | HistGradientBoosting |
| `trained_model_5.pkl` | LightGBM |
| `final_model.pkl` | LightGBM reentrenado con todo train |

## Cómo ejecutarlo

Usa Python 3.13 y ejecuta los comandos desde la raíz del proyecto. Puedes arrancar la app con el modelo y los Parquet incluidos. Las dependencias fijan scikit-learn 1.8.0, la versión que figura en los modelos guardados.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

### Evaluación y reentrenamiento

```bash
python src/evaluation.py    # evalúa el modelo incluido
python src/training.py      # reentrena y sobrescribe models/final_model.pkl
```

Para regenerar los datos desde cero, ejecuta los notebooks 01 a 06 en orden. La descarga de AIDev utilizada en el proyecto ocupa unos 2,6 GB. Los notebooks 07 y 08 cubren la selección del modelo y su evaluación.

## Limitaciones

- Test es un único mes: el AUC de test puede ser algo optimista; la referencia prudente es la validación cruzada.
- Las features de tamaño incluyen todos los commits del PR, también los posteriores a la revisión.
- El agente es una etiqueta inferida por AIDev, no un dato oficial de GitHub.
- Los agentes cambian deprisa: el modelo envejecerá y habrá que reentrenarlo (*data drift*).

## Trabajo futuro

- Detectar el agente automáticamente en la app.
- Simulaciones "¿y si…?" para el desarrollador: qué pasaría con otro agente o un PR más pequeño.
- Reentrenamiento periódico con PRs nuevos y seguimiento del *drift*.

## Atribución de los datos

Los dos archivos Parquet incluidos se derivan del subconjunto curado de AIDev v5. Unimos las tablas de origen, filtramos los PRs y calculamos las variables de entrenamiento y evaluación. La ficha indica CC BY 4.0 y aclara que el contenido de los repositorios de origen conserva sus propias licencias. [Ficha y notas de licencia de AIDev](https://huggingface.co/datasets/hao-li/AIDev#license) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Li, H., Zhang, H. y Hassan, A. E. (2025). *The Rise of AI Teammates in Software Engineering (SE) 3.0: How Autonomous Coding Agents Are Reshaping Software Engineering*. [arXiv:2507.15003](https://arxiv.org/abs/2507.15003)
