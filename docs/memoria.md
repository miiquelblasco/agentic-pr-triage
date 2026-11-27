# Memoria del proyecto: Agentic PR Triage

[English](memoria.en.md) · [README en español](../README.md)

## Resumen (estado a 26/11/2026)

En este proyecto estudiamos si los datos disponibles cuando un agente abre un *pull request* (PR) sirven para estimar el riesgo de que se cierre sin merge. Partimos de AIDev v5 y, después de filtrar los casos sin interacción humana registrada y los *self-merges* sin revisión, nos quedamos con 140.150 PRs. Aproximadamente tres de cada diez acabaron cerrados sin merge. Entrenamos con los 112.120 PRs más antiguos y reservamos los 28.030 más recientes para la prueba final. Dentro del conjunto de entrenamiento, agrupamos la validación cruzada por repositorio.

En el análisis exploratorio, las diferencias más claras aparecieron en el agente, el tipo de tarea y la popularidad del repositorio. Con 13 variables de entrada comparamos cinco clasificadores. Random Forest, LightGBM e HistGradientBoosting quedaron muy cerca, alrededor de 0,656 de ROC-AUC en la primera validación. Elegimos LightGBM por su estabilidad entre grupos de repositorios, su tiempo de entrenamiento y el tamaño del archivo. El modelo final obtuvo 0,661 en validación cruzada y 0,700 en test. Si el revisor empieza por el 30 % de los PRs con mayor riesgo, encuentra allí aproximadamente la mitad de los que acabaron cerrados sin merge. La aplicación de Streamlit lleva este resultado a un PR nuevo y muestra su percentil de riesgo.

## 1. Problema y contexto de negocio

Un agente de programación puede abrir un PR en cuanto termina una tarea. El equipo que mantiene el repositorio todavía tiene que leer el cambio, decidir si encaja y pedir correcciones cuando hacen falta. Si un *maintainer* llega el lunes y tiene 40 PRs de agentes pendientes, ¿por cuál empieza? Algunos proyectos de código abierto han optado por cerrar automáticamente PRs externos y otros, como Apache Airflow, han desarrollado su propio triaje. En nuestro caso planteamos una decisión más concreta, que es ordenar la cola de revisión por el riesgo de cierre sin merge.

El revisor es el usuario principal. Si ve antes un problema corregible, puede pedir cambios mientras el autor aún tiene presente el trabajo. Si corresponde cerrar el PR, puede comunicar la decisión pronto. Para el desarrollador que usa el agente, el ranking también puede servir para decidir si envía un cambio, lo revisa primero o delega ese tipo de tarea en otro agente. A un proveedor de agentes le interesa saber en qué tipos de PR cae la tasa de aceptación. La aplicación actual muestra el percentil y las recomendaciones concretas al desarrollador quedan como ampliación.

En una prueba con revisores, podríamos estimar el ahorro multiplicando los cierres detectados a tiempo por las horas de revisión evitadas por caso. En este proyecto medimos cuántos cierres aparecen en los primeros puestos de la cola. El tiempo hasta recibir *feedback* y las horas ahorradas serían medidas de un despliegue real. Por cómo se usa, la herramienta encaja como funcionalidad dentro del flujo de GitHub.

## 2. Datos

### Fuente

Utilizamos el subconjunto curado de AIDev v5 (AIDev-7.6M), publicado en Hugging Face como `hao-li/AIDev`. Incluye 361.296 PRs de agentes en unos 25.400 repositorios con más de 100 estrellas y cubre hasta el 31 de marzo de 2026. La versión 5 corrige un truncado de las versiones anteriores, que limitaban a 30 los elementos de algunas tablas de detalle por PR. [Ficha de AIDev](https://huggingface.co/datasets/hao-li/AIDev)

| Tabla | Filas aproximadas | Información que utilizamos |
|---|---:|---|
| `pull_request` | 361.000 | Identificador, agente, título, descripción, estado y fechas |
| `repository` | 25.400 | Lenguaje, estrellas, *forks* y licencia |
| `pr_reviews` | 542.000 | Revisiones y tipos de revisión |
| `pr_comments` | 676.000 | Comentarios y autores |
| `pr_timeline` | 6,5 millones | Eventos, actores y fechas de merge y cierre |
| `pr_commit_details` | 12,1 millones | Ficheros, *commits*, líneas cambiadas y tests |

### Pre-filtrado de columnas

La primera descarga de `pr_commit_details` llevaba unas dos horas cuando falló. Al abrir la tabla en Data Studio de Hugging Face vimos que parte del volumen venía de repetir los totales de cada *commit* en todas sus filas de fichero. Volvimos a descargar la tabla con el argumento `columns` de `pd.read_parquet` y conservamos `pr_id`, `sha`, `filename`, `author`, `committer`, `status`, `additions` y `deletions`.

| Columnas descartadas | Motivo |
|---|---|
| `commit_stats_additions`, `commit_stats_deletions` | Totales por *commit* repetidos por fichero y calculables a partir de `additions` y `deletions` |
| `commit_stats_total`, `changes` | Sumas derivables de otras columnas |
| `message` | Texto repetido que ocupa espacio y añade información parecida a la del título |
| `patch` | Diff completo, voluminoso y parcialmente enmascarado |

### Agregación a una fila por PR (`02_Procesamiento`)

Para entrenar necesitamos una fila por PR. Las cuatro tablas de detalle traen varias, así que las resumimos por `pr_id` antes de unirlas. Por ejemplo, de las revisiones guardamos cuántas hubo de cada tipo y cuándo se produjo la primera. En los eventos de merge conservamos el actor y la fecha, teniendo en cuenta los duplicados con el mismo actor. Para los cierres usamos el último evento `closed` y guardamos también el número de veces que se cerró el PR.

| Tabla | Columnas creadas |
|---|---|
| `pr_reviews` | `post_n_rev_approved`, `post_n_rev_commented`, `post_n_rev_dismissed`, `post_n_rev_changes`, `post_bot_reviews`, `post_human_reviews`, `post_total_revs`, `post_first_rev` |
| `pr_timeline` | `post_merged_by`, `post_merged_at`, `post_closed_by`, `post_closed_at`, `post_n_closed` |
| `pr_comments` | `post_bot_comments`, `post_human_comments`, `post_total_comments`, `post_first_comment` |
| `pr_commit_details` | `n_modified`, `n_added`, `n_removed`, `n_renamed`, `n_test_files`, `has_tests`, `pct_test_files`, `n_files`, `n_additions`, `n_deletions`, `n_commits`, `post_n_authors`, `post_n_committers` |

Para obtener los recuentos por estado usamos ficheros distintos. El prefijo `post_` identifica información posterior a la apertura. La reservamos para preparar y comprobar la muestra, y la excluimos de las variables del modelo para evitar *leakage*.

### Unión (`03_Unificacion`)

Usamos `pull_request` como tabla base y añadimos los cuatro resúmenes mediante `left join` por `pr_id`. La información de `repository` se une por `repo_id` y lleva el prefijo `repo_`. El resultado es `prs_full.parquet`, con 361.296 filas y una fila por PR. Rellenamos con cero los conteos de eventos ausentes y mantenemos como nulos las fechas, los actores y los campos de commits cuando faltan datos.

## 3. Limpieza, filtrado y target (`04_LimpiezaEDA`)

### Diagnóstico

Lo primero que comprobamos fue que `id` era único. Los nulos de fechas y actores eran coherentes con `merged_at` y `closed_at`, porque muchos correspondían a eventos que nunca se habían producido. En las columnas de commits encontramos otro patrón. Faltaban todas a la vez en 1.398 de los PRs que quedaban tras retirar los abiertos.

### Embudo de filas

Para construir la muestra teníamos que saber cómo acabó el PR, disponer del detalle del cambio y poder identificar quién lo mergeó o cerró. El filtro que más redujo el conjunto fue el de intervención humana. Antes de aplicarlo había 330.133 casos, de los cuales 177.872 (53,9 %) se habían resuelto sin una revisión ni un comentario humano registrado. De esos PRs, 134.287 se mergearon (75,5 %) y 43.585 se cerraron sin merge (24,5 %). En el 78,6 % de los mergeados, el actor era el propio autor. El 21,4 % restante podía incluir tanto aceptaciones silenciosas como merges en bloque, dos situaciones que los registros disponibles no permiten distinguir.

| Paso | PRs restantes |
|---|---:|
| Tabla unificada | 361.296 |
| Con resultado conocido | 332.406 |
| Con detalle de commits | 331.008 |
| Con actor de merge o cierre conocido | 330.133 |
| Con revisión o comentario humano | 152.261 |
| Tras excluir los *self-merges* sin revisión | 140.150 |

En el último paso quitamos 12.111 PRs que su autor había mergeado y que solo tenían comentarios (alrededor del 8 % del conjunto anterior al filtro). En esos casos, el propio autor podía ser quien había comentado. Conservamos los merges hechos por un tercero y los del propio autor cuando había al menos una revisión, siempre dentro de la muestra que superó los filtros anteriores. Esta regla nos acerca al tipo de PR que necesita triaje, aunque deja fuera algunos casos que un tercero pudo revisar en silencio.

### Target

Definimos `target = 1` si el PR acabó cerrado sin merge y `target = 0` si se mergeó. El reparto quedó en 70,7 % de mergeados y 29,3 % de cerrados sin merge. Con esa distribución, un clasificador que diga siempre «mergeado» ya consigue un 70,7 % de *accuracy* en el conjunto global y recupera cero casos de la clase 1. Por eso evaluamos el orden de las puntuaciones con ROC-AUC. Para estudiar qué ocurre al fijar un umbral, también nos interesan el *recall*, la *precision* y el F1 de la clase 1. Durante el entrenamiento usamos ponderación de clases.

### Columnas fuera del modelo

Quitamos las `post_`, `state`, `closed_at` y `merged_at` porque recogen información posterior a la predicción. También descartamos los identificadores `id`, `number`, `user_id`, `user`, `repo_url`, `html_url` y `repo_full_name`. Guardamos `repo_id` para agrupar la validación y `created_at` para hacer el corte temporal.

### Split temporal

Ordenamos por `created_at` y cortamos en el cuantil 0,8, el 8 de marzo de 2026. Así entrenamos con PRs más antiguos y hacemos la prueba con los que llegaron después. Train tiene 112.120 PRs y un reparto de 70,3 % de mergeados y 29,7 % de cierres sin merge. En test, del 8 al 31 de marzo, quedan 28.030 con un reparto de 72,2 % y 27,8 %. El último 20 % de la muestra cabe en unas tres semanas, lo que da una idea del ritmo al que crecía el volumen de PRs. Dentro de train usamos `GroupKFold` por `repo_id`. En cada fold, los PRs de un repositorio quedan juntos y los repositorios de validación quedan fuera del entrenamiento de ese fold.

## 4. Análisis exploratorio (`05_EDA`)

### Variables numéricas

Empezamos por mirar las distribuciones y por comparar, con diagramas de caja, los PRs mergeados y los cerrados sin merge. Encontramos colas largas, con asimetrías entre 1,4 y 141. Aplicar `log1p` reduce la asimetría de `n_additions`, `n_deletions`, `repo_stars` y `repo_forks`. En `n_files` y `n_modified` también ayuda, aunque la cola sigue siendo visible. `n_renamed` y `n_removed` concentran muchos ceros, así que consideramos convertirlas en indicadores o sustituirlas. `pct_test_files` ya está entre 0 y 1 y conservamos esa escala en este análisis.

Hubo bastante solapamiento entre las clases. Las estrellas del repositorio daban la diferencia más visible. La mediana rondaba las 3.300 para los PRs cerrados sin merge y las 2.000 para los mergeados. También vimos una asociación entre crear ficheros nuevos (`n_added`) y el cierre sin merge. En `n_commits` aparecían más casos de un solo *commit* entre los cerrados sin merge, junto con un pico en 30 que podría venir de la recogida. Como esos recuentos pueden incluir *commits* de corrección tras la revisión, decidimos excluir la variable.

### Variables categóricas y booleanas

Al comparar con una tasa de cierre cercana al 30 %, las mayores diferencias aparecían entre agentes. Codex tenía un 43 %, Cursor un 37 % y Claude Code un 33 %, frente al 25 % de Copilot y al 24 % de Devin. Conviene leer esas tasas junto con el volumen. Copilot y Claude Code tienen del orden de 95 mil PRs en conjunto, mientras que Jules ronda los 1.200. Parte de las diferencias puede venir de quién usa cada agente o de las tareas que se le encargan. El cruce por tipo de tarea, que hacemos más adelante, permite examinar una parte de esa cuestión.

Para el lenguaje observamos tasas entre el 23 % (C#) y el 48 % (Zig). La posible relación con la popularidad del repositorio quedó pendiente de revisar. Ante tantas categorías, agrupamos las poco frecuentes al codificarlas. En los *forks* la tasa era del 38 %, frente al 30 % en el resto, pero solo representaban el 0,8 % de la muestra. Con `has_tests` las tasas eran prácticamente iguales, del 29,4 % con tests y del 29,9 % sin ellos.

### Correlaciones

Usamos un mapa de correlaciones para localizar variables que repetían parte de la información. `n_files` correlacionaba con `n_modified` (0,92), `n_added` (0,72) y `n_test_files` (0,72). Ese patrón nos llevó a separar el tamaño del PR de la composición de los cambios. También encontramos una correlación de 0,96 entre `repo_stars` y `repo_forks`, y de 0,69 entre `has_tests` y `pct_test_files`.

La correlación lineal más alta con el target era la de la popularidad del repositorio (entre 0,18 y 0,19). El resto quedaba cerca de cero. Pearson mide relaciones lineales y es sensible a las colas largas, algo que tuvimos en cuenta al probar modelos de árboles capaces de aprovechar interacciones. Dedicamos la exploración detallada a las variables candidatas al modelo. Las `post_` ya habían cumplido su función en la preparación de la muestra.

## 5. Creación y selección de variables (`06_Features`)

Las decisiones anteriores las aplicamos por igual a train y test. En el mismo notebook hicimos una segunda exploración, más acotada, para comprobar las proporciones y estudiar las variables nuevas en train.

### Columnas relativizadas

Antes de dividir los recuentos por el tamaño del PR, comprobamos que `n_modified`, `n_added`, `n_renamed` y `n_removed` sumaban exactamente `n_files` en todos los casos comprobados. Así pudimos conservar `n_files` como medida de tamaño y representar la composición con `pct_added_files`, `pct_renamed_files` y `pct_removed_files`. La proporción de ficheros modificados (`pct_modified`) se deduce de las otras tres.

En 1.401 PRs el recuento de ficheros era cero. Al dividir aparecían nulos, un problema que ya afectaba a `pct_test_files` desde el procesamiento inicial. Dejamos esas proporciones en cero y revisamos sus estadísticas descriptivas. Las líneas añadidas y borradas se mantuvieron en valores absolutos. Su correlación entre sí era moderada (0,35) y con `n_files` quedaba alrededor de 0,14.

### Tipo de tarea (`task_type`)

Al revisar títulos vimos ejemplos como `fix:` y `feat(ui):`, que siguen la convención de *Conventional Commits*, y otros que empiezan por verbos como `Add` o `Fix`. En los dos casos, la primera palabra daba una pista sobre la tarea. Para decidir cuántas palabras revisar, ordenamos las más frecuentes y calculamos su cobertura acumulada. Las diez primeras cubrían alrededor del 75 % de los títulos y las treinta primeras, el 84 %. A partir de ahí la curva se aplanaba y empezaban a aparecer nombres de proyectos, así que tomamos treinta como referencia para construir el diccionario.

Agrupamos las palabras en siete tipos (`fix`, `feat`, `docs`, `refactor`, `perf`, `chore` y `test`). Palabras ambiguas como `make` o `run` quedaron en `other`, junto con las que no estaban en el diccionario. Esa categoría acabó representando el 21,8 % de train. Una vez creada la variable, comparamos las tasas de cierre. `chore`, `docs` y `refactor` rondaban el 20 % (20,7 % al juntarlas), mientras que `feat`, `fix` y `perf` se movían aproximadamente entre el 30 % y el 33 %.

El cruce por agente mostró que Codex seguía con tasas altas en varios tipos de tarea. Claude Code y Copilot se parecían en mantenimiento, pero en `feat` registraban un 37 % y un 23 %, respectivamente. En `fix` la diferencia iba en la misma dirección. Este patrón sugiere una interacción que los árboles pueden recoger con las dos variables originales. Para Cursor y Jules, algunas combinaciones tenían demasiado pocos casos para interpretarlas con la misma confianza.

### Descripción del PR

Creamos `body_len` contando los caracteres de la descripción. Los PRs sin descripción quedaron con longitud cero. Al comprobar la distribución, la mediana estaba en torno a los 1.800 caracteres.

### Columnas eliminadas

| Motivo | Columnas |
|---|---|
| Posible información posterior a la apertura | `n_commits` |
| Redundancia | `repo_forks`, `n_test_files`, `has_tests` |
| Recuentos sustituidos por proporciones o deducibles | `n_added`, `n_renamed`, `n_removed`, `n_modified` |
| Poca presencia en la muestra | `repo_is_forked` |
| Texto del que ya se habían extraído variables | `title`, `body` |

Nos quedamos con nueve variables numéricas (`n_files`, `n_additions`, `n_deletions`, `body_len`, `repo_stars`, `pct_test_files`, `pct_added_files`, `pct_renamed_files`, `pct_removed_files`) y cuatro categóricas (`agent`, `task_type`, `repo_language`, `repo_license`). Conservamos aparte `repo_id`, `created_at` y `target`. Estas trece columnas son las que recibe el pipeline de entrenamiento. La limitación de los recuentos de tamaño históricos se comenta en el apartado 9.

## 6. Modelado y validación (`07_Entrenamiento`)

Probamos los cinco clasificadores sobre la misma muestra de 30.000 PRs de train y con las mismas cinco particiones de `GroupKFold`. Cada pipeline usa un `ColumnTransformer` con tres ramas. Para los tamaños y recuentos imputamos la mediana, aplicamos `log1p` y escalamos con `StandardScaler`. Para las proporciones usamos los mismos pasos de imputación y escalado. En las categóricas rellenamos los faltantes con `desconocido` y aplicamos `OneHotEncoder`, que agrupa las categorías con menos de 100 PRs. El preprocesado se ajusta con el entrenamiento de cada fold y se aplica después a su validación. En la comprobación del notebook, las 13 columnas de entrada se convierten en 79.

Utilizamos `GridSearchCV`, con ROC-AUC como métrica, y activamos la ponderación de clases (`class_weight='balanced'`). En cada pareja de PRs con resultados distintos, el ROC-AUC cuenta un punto si el PR cerrado sin merge recibe más riesgo que el mergeado y medio si las puntuaciones empatan. El `DummyClassifier` predice siempre la clase mayoritaria, «mergeado». Da la misma puntuación de riesgo a todos los PRs, así que empata todas las parejas y obtiene 0,500.

| Modelo | ROC-AUC en validación | Mejores parámetros de la primera búsqueda |
|---|---:|---|
| Random Forest | 0,657 | `max_depth=10`, `n_estimators=300` |
| LightGBM | 0,656 | `learning_rate=0.05`, `max_depth=3`, `n_estimators=200` |
| HistGradientBoosting | 0,654 | `learning_rate=0.1`, `max_depth=3` |
| Regresión logística | 0,614 | `C=0.01` |
| Árbol de decisión | 0,605 | `max_depth=20`, `min_samples_leaf=200` |
| Baseline (`DummyClassifier`) | 0,500 | Clase mayoritaria |

El resultado de los tres modelos de conjunto quedó entre 0,654 y 0,657, una diferencia menor que la variación habitual entre folds. Los tres superaron a la regresión logística en unos cuatro puntos de AUC. Esto es compatible con relaciones no lineales o con interacciones como la de agente y tarea. En general funcionaron mejor las configuraciones sencillas, con mayor regularización, menos profundidad o menos iteraciones. Varias quedaron en el borde de la primera rejilla.

### Modelo final: LightGBM

Nos quedamos con LightGBM porque, con un AUC parecido al de Random Forest, variaba menos entre folds (0,022 frente a 0,028), entrenaba más rápido y ocupaba 0,3 MB frente a 16 MB. Probamos otra rejilla más estrecha alrededor del resultado inicial, con `learning_rate` entre 0,02 y 0,05, `max_depth` entre 2 y 4 y `n_estimators` entre 100 y 300. Elegimos `learning_rate=0.05`, `max_depth=3` y `n_estimators=300`. Al mirar las dos búsquedas en conjunto había configuraciones cercanas con peor resultado y el AUC apenas se movió al afinar los parámetros.

Reentrenamos LightGBM con los 112.120 PRs de train. El AUC fue de 0,713 en esos datos y de 0,661 ± 0,023 en validación cruzada, una diferencia compatible con cierto sobreajuste. Guardamos el mejor ajuste de cada búsqueda en `trained_model_1.pkl` a `trained_model_5.pkl` y el pipeline final en `final_model.pkl`.

## 7. Evaluación en test (`08_Evaluacion`)

Una vez elegido el modelo final, lo evaluamos sobre los 28.030 PRs del 8 al 31 de marzo. En ese periodo, el 27,8 % acabó cerrado sin merge.

| Medida | Resultado |
|---|---:|
| ROC-AUC en test | 0,700 |
| ROC-AUC en validación cruzada | 0,661 |
| ROC-AUC en test para repos vistos en train (82 % de los PRs) | 0,703 |
| ROC-AUC en test para repos nuevos (18 % de los PRs) | 0,689 |
| Recall de la clase 1 con umbral 0,5 | 62 % |
| Precision de la clase 1 con umbral 0,5 | 42 % |

La prueba temporal sale algo mejor que la validación cruzada. La diferencia entre repositorios vistos y nuevos en test es de 0,014. También hay variación entre folds (±0,023) y el test recoge un periodo corto en el que quedaron fuera PRs recientes que aún tardarían en resolverse. Por eso usamos 0,66 como estimación prudente al hablar de repositorios nuevos. Con un umbral de 0,5, la ponderación de clases favorece señalar más casos de riesgo. Recuperamos un 62 % de los cierres y, entre los PRs señalados, el 42 % pertenecía a esa clase. Para ordenar la cola usamos directamente las puntuaciones.

### Valor para el revisor

Imaginemos que el equipo solo puede revisar primero una parte de la cola. Ordenamos los PRs de test de mayor a menor riesgo y contamos cuántos de los cierres reales aparecen arriba. Así podemos comparar el mismo esfuerzo de revisión con el que haría falta si la cola estuviera en orden aleatorio.

| Primer tramo revisado | Cierres sin merge encontrados | Tasa de cierre dentro del tramo |
|---|---:|---:|
| 10 % de mayor riesgo | 23 % | 65 % |
| 20 % de mayor riesgo | 38 % | 53 % |
| 30 % de mayor riesgo | 50 % | 46 % |

Si el revisor empieza por el 30 % de mayor riesgo, encuentra cerca de la mitad de los cierres. En una cola aleatoria esperaría encontrar el 30 %. Incluso en el primer 10 %, la tasa de cierre sube a un 65 % frente a una media de aproximadamente el 28 %. Para el equipo, esto significa que con el mismo número de revisiones iniciales puede detectar antes una parte mayor de los casos que acabarán cerrados sin merge.

### Qué pesa en la decisión (`permutation_importance` en test)

Para entender qué variables usa LightGBM, desordenamos los valores de una columna cada vez en el conjunto de test y medimos cuánto cae el ROC-AUC. Repetimos el cálculo cinco veces por variable y comparamos las caídas medias. La mayor aparece con `repo_stars`. Después vienen `n_additions`, `agent`, `n_deletions`, `repo_license` y `n_files`. `task_type` también aporta señal, mientras que `body_len`, `pct_removed_files` y `pct_renamed_files` apenas cambian el resultado.

En el EDA, las medidas de tamaño por separado apenas distinguían las clases. Al combinarlas con otras variables, varias aparecen entre las más importantes. La permutación mide cuánto depende de ellas el ranking del modelo. Saber si una variable aumenta o reduce la puntuación, o si causa el cierre, requeriría un análisis distinto.

## 8. App: predicción de un PR nuevo (`app/app.py`)

En la aplicación de Streamlit pegamos la URL de un PR de GitHub y elegimos el agente y el tipo de tarea. Quien ha lanzado el agente conoce esos dos datos y la aplicación los pide de forma explícita. En `src/data_processing.py`, `obtener_pr()` consulta el PR y el repositorio. A continuación, `crear_features()` prepara las 13 variables de entrada, con la lógica de los notebooks 02 y 06. Por ejemplo, cuenta los caracteres de la descripción y calcula la proporción de ficheros de test y de ficheros nuevos. Después el pipeline de LightGBM aplica el preprocesado que aprendió en entrenamiento y calcula la puntuación.

La app compara esa puntuación con las de los 28.030 PRs de test. Si devuelve un percentil 90, el nuevo PR tiene una puntuación superior a la de alrededor del 90 % de los PRs de referencia. Mostramos la posición relativa porque las probabilidades del modelo están sin calibrar y el entrenamiento usa ponderación de clases.

Para la demo dejamos algunas simplificaciones. Las consultas se hacen sin token, con un límite de 60 peticiones por hora, y por PR se leen como máximo 100 ficheros. `pct_renamed_files` y `pct_removed_files` se fijan en cero. Son dos de las variables con menor importancia por permutación. Si se prueba con un PR que ya está cerrado, la respuesta de GitHub puede reflejar cambios hechos después de la revisión.

## 9. Limitaciones y próximos pasos

El filtro de intervención humana recoge lo que quedó registrado. Algunas aceptaciones de terceros pudieron ser revisiones silenciosas, y otras, merges en bloque. Además, `post_human_reviews` y `post_human_comments` cuentan a cualquier persona, incluido el autor. Cuando el campo `user` identifica al bot, un *self-merge* puede quedar encubierto. La etiqueta del agente también es una inferencia de AIDev a partir de cuentas, etiquetas o firmas.

La limitación más importante para usar el modelo al abrir un PR está en las fechas de las variables. Las medidas de tamaño del histórico recogen todos los *commits*, incluidos los que se añadieron en respuesta a una revisión. Con las columnas descargadas no pudimos reconstruir el PR tal como estaba al abrirse, por lo que excluimos `n_commits`. Los eventos `committed` de `pr_timeline` serían un punto de partida para fechar los cambios y recalcular esas variables. Algo parecido ocurre con las estrellas y los *forks*, que corresponden al momento de recogida de los datos.

El test cubre un periodo corto de marzo de 2026. Algunos PRs recientes que acabarían cerrándose seguían abiertos cuando se recogieron los datos. Además, el AUC varía entre grupos de repositorios en torno a 0,02-0,03 y los agentes cambian con rapidez. Para mantener el modelo habría que controlar el *data drift* y reentrenar con PRs nuevos. En la aplicación, se podría detectar el agente automáticamente y explorar qué ocurre al simular otro agente o un PR de menor tamaño antes de convertir esas simulaciones en recomendaciones al autor.

## Atribución de los datos

Los dos archivos Parquet incluidos se derivan del subconjunto curado de AIDev v5. Unimos las tablas de origen, filtramos los PRs y calculamos las variables de entrenamiento y evaluación. La ficha indica CC BY 4.0 y aclara que el contenido de los repositorios de origen conserva sus propias licencias. [Ficha y notas de licencia de AIDev](https://huggingface.co/datasets/hao-li/AIDev#license) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Li, H., Zhang, H. y Hassan, A. E. (2025). *The Rise of AI Teammates in Software Engineering (SE) 3.0: How Autonomous Coding Agents Are Reshaping Software Engineering*. [arXiv:2507.15003](https://arxiv.org/abs/2507.15003)
