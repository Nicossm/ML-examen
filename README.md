# Predicción de precios de viviendas en Ames, Iowa

Informe técnico del proyecto de Machine Learning del semestre. Resume el notebook `notebooks/Housing_Prices_ML_EFT.ipynb`, que reúne las tres evaluaciones parciales (EP1, EP2 y EP3) y permite reproducir cada resultado. Las secciones del notebook se citan entre paréntesis (por ejemplo, "sección 48").

## Asignatura e integrantes del equipo

| | |
|---|---|
| Asignatura | MLY1101 Machine Learning |
| Evaluación | Evaluación Final Transversal (EFT), 2026 |
| Caso | B: predicción de precios de viviendas (House Prices) |
| Integrantes | Nicolas Osses y Javier Sagredo |

## Resumen

Construimos un modelo que estima el precio de venta de una vivienda residencial en Ames, Iowa, como apoyo a la tasación profesional. Comparamos cuatro modelos supervisados (Ridge, Lasso, Random Forest y XGBoost), ajustamos sus hiperparámetros con validación cruzada, probamos cuatro técnicas de ensamble y usamos K-Means para estudiar el sesgo geográfico del dataset.

El modelo elegido es Lasso con `alpha` = 0,000174. En el test (582 casas que no se usaron para entrenar ni para elegir) cumple los seis KPI fijados al inicio del proyecto: R² de 0,948, RMSE de 19.241 USD, MAPE de 6,77 % y una diferencia de 6,1 puntos de MAPE entre el barrio mejor y el peor predicho, bajo el máximo de 8. Un stacking de Lasso y XGBoost tuvo menos error (RMSE de 17.574 USD en test), pero supera a Lasso por 0,66 puntos de R² de validación, menos del punto que exige la regla de elección para cambiar a un modelo menos interpretable. Lasso explica cada tasación como una suma de aportes por variable.

Las instrucciones para ejecutar el proyecto están en la sección 4 de este informe.

---

## 1. Contexto: metodología CRISP-DM

El proyecto sigue CRISP-DM (*Cross-Industry Standard Process for Data Mining*), un proceso de seis fases que se recorre de forma iterativa. Cada evaluación parcial cubrió una parte del ciclo:

| Fase | Qué se hizo | Evaluación | Notebook |
|---|---|---|---|
| 1. Comprensión del negocio | Problema, objetivos, KPI y criterio de salida, fijados antes de tocar los datos | EP1 | Parte 0 |
| 2. Comprensión de los datos | Diccionario de las 82 variables, correlaciones, distribuciones, nulos, outliers y sesgos del dataset | EP1 y EP2 | A1 a A5, A11, secciones 1 y 2 |
| 3. Preparación de los datos | Imputación, indicadores binarios, poda de redundancia y codificación (EP1); pipelines por familia de modelos (EP2) | EP1 y EP2 | A6 a A10, secciones 3 a 18 |
| 4. Modelado | Cuatro modelos con parámetros iniciales (EP2); búsqueda de hiperparámetros y ensambles (EP3) | EP2 y EP3 | Secciones 19 a 22 y 28 a 45 |
| 5. Evaluación | Test, error por segmento, generalización, selección y uso para el tasador | EP2 y EP3 | Secciones 23 a 27, 46 a 51 y 53 |
| 6. Despliegue | Fuera del alcance. Queda el modelo entrenado y una función de tasación | EP3 | Secciones 51 y 52 |

El trabajo volvió a fases anteriores cuatro veces, y cada vuelta cambió una decisión:

- El diagnóstico de multicolinealidad obligó a volver a la preparación para eliminar variables redundantes (A8).
- En la EP1 el escalado y el target encoding se ajustaban con todo el dataset, lo que filtraba información del test. Se reordenó la preparación (A10) y la EP2 la rehízo con pipelines que se ajustan dentro de cada fold.
- La auditoría de equidad mostró que entrenar sobre el logaritmo del precio reparte mejor el error entre barrios (A11.7). Todos los modelos desde la EP2 lo hacen.
- En la EP2, Random Forest y XGBoost quedaron fuera por sobreajuste, y eso definió el foco de la búsqueda de hiperparámetros de la EP3.

## 2. Desarrollo

### 2.1 Comprensión del negocio

#### Descripción del problema de negocio

La tasación de una vivienda depende del juicio de un perito. Cada tasación requiere una visita y un informe manual, dos peritos pueden llegar a valores distintos para la misma casa y el criterio detrás del valor rara vez queda escrito. Para corredoras, bancos hipotecarios y plataformas de compraventa, un valor mal estimado tiene costos: casas sobrevaloradas que pasan meses sin venderse, casas subvaloradas que significan una pérdida para el vendedor y créditos respaldados por garantías mal estimadas.

El proyecto estima el precio de venta de una vivienda a partir de sus características físicas, de calidad y de ubicación. Es un problema de regresión supervisada: la variable objetivo es `SalePrice`, el precio transado en dólares. El modelo estima el valor de mercado, entendido como el precio en una venta normal entre partes independientes.

#### Objetivos del proyecto

Objetivo general: construir un modelo que estime el precio de una vivienda residencial con un error acotado y parejo entre barrios, y que permita justificar cada estimación.

Objetivos específicos:

1. Caracterizar el dataset con un análisis exploratorio que muestre la calidad de los datos, las anomalías y las variables más relacionadas con el precio.
2. Construir una preparación de datos reproducible, sin fuga de información del test.
3. Medir los sesgos del dataset y usar K-Means para ver si los atributos físicos de una casa reconstruyen su barrio.
4. Comparar cuatro modelos supervisados con una regla de elección fijada antes de ver los resultados.
5. Ajustar los hiperparámetros con validación cruzada y medir qué aportan los ensambles.
6. Evaluar la capacidad de generalización, abrir el test una sola vez, elegir el modelo final y traducirlo en una herramienta para el tasador.

Alcance: viviendas de zonas residenciales de Ames, con precios de 2006 a 2010.

#### Criterios de éxito

Los criterios se fijaron en la EP1, antes de entrenar cualquier modelo, y no cambiaron en el semestre:

1. Criterio de salida: un modelo es apto solo si cumple los seis KPI a la vez en el test.
2. Regla de elección: entre los aptos gana el de menor RMSE de validación cruzada. Si un modelo más interpretable queda a menos de 1 punto de R² de validación del mejor, se elige el más interpretable (primero los lineales y, entre ellos, el que usa menos variables).
3. Si ningún modelo cumple, no se bajan los umbrales: se vuelve a una fase anterior de CRISP-DM.

El modelo se elige con la validación cruzada sobre train, no con el test, para que el test quede como una medición independiente.

#### Métricas utilizadas y sus umbrales

| KPI | Umbral | Qué controla | Por qué ese número |
|---|---|---|---|
| R² | ≥ 0,85 | Qué parte de la variación de los precios explica el modelo | Desde ese nivel, un RMSE de 30.000 USD es consistente con la desviación estándar de `SalePrice` (78.555 USD) |
| RMSE | ≤ 30.000 USD | Error en dólares, castigando más los errores grandes | Equivale a 0,38 desviaciones estándar de `SalePrice` |
| MAE | ≤ 20.000 USD | Error promedio en dólares | Cerca del 12 % del precio mediano (160.000 USD) |
| MAPE | ≤ 12 % | Error relativo al precio de cada casa | Consistente con el MAE sobre el precio mediano |
| Brecha de R² entre train y test | ≤ 5 puntos | Sobreajuste | Sobre esa diferencia, la brecha deja de explicarse por la variación del muestreo |
| Brecha de MAPE entre el barrio mejor y el peor predicho | ≤ 8 puntos | Equidad territorial | Se fijó antes de la auditoría de equidad. Usa los barrios con al menos 10 casas en test |

Los indicadores de negocio (tiempo de tasación, porcentaje de casas tasables sin perito, tasa de derivación a revisión manual) son la razón del proyecto, pero necesitan un modelo desplegado y no se miden aquí.

### 2.2 Comprensión de los datos

#### Descripción de las fuentes de datos utilizadas

Usamos el Ames, Iowa Housing Dataset, compilado por Dean De Cock (2011) a partir de los registros de la oficina de tasación de la ciudad de Ames. Es un dataset público de uso educativo. Como viene de un registro oficial, las características de las casas no son autodeclaradas y `SalePrice` es el precio efectivamente transado, no un precio de publicación.

| | |
|---|---|
| Registros | 2.930 ventas de viviendas |
| Columnas | 82: 20 continuas, 14 discretas, 23 ordinales, 23 nominales y 2 identificadores (`Order`, `PID`) |
| Período de venta | 2006 a 2010 |
| Barrios | 28 |
| `SalePrice` | Mediana de 160.000 USD, media de 180.796 USD, mínimo de 12.789 USD y máximo de 755.000 USD |

Herramientas de trabajo:

| Herramienta | Uso | Por qué |
|---|---|---|
| GitHub | Un repositorio por evaluación ([P1](https://github.com/Nicossm/Housing_Prices_ML_P1), [P2](https://github.com/javisagredo-dev/Housing_Prices_ML_P2), [P3](https://github.com/Nicossm/Housing_Prices_ML_P3)). En la EP1 y la EP2, una rama por integrante integrada con pull requests | Los dos integrantes trabajan en paralelo y cada cambio queda registrado |
| Google Colab | Ejecución del notebook | El mismo entorno para los dos integrantes, con las versiones de `requirements.txt` |
| Google Drive | Carpeta del proyecto montada desde Colab | Lo que genera el notebook queda guardado entre sesiones, y el notebook no recalcula lo que ya existe |
| Python | pandas y numpy, matplotlib y seaborn, scikit-learn, XGBoost, category_encoders y joblib | Librerías estándar de ciencia de datos, con versiones fijas |
| Markdown | Cada decisión se documenta junto al código que la implementa | Texto plano que se versiona en Git |

#### Análisis exploratorio de los datos (EDA)

Variables más relacionadas con el precio (correlación de Pearson con `SalePrice`, dataset original, A3):

| Variable | Correlación |
|---|---|
| `Overall Qual` (calidad general, nota de 1 a 10) | 0,799 |
| `Gr Liv Area` (superficie habitable) | 0,707 |
| `Garage Cars` (capacidad del garage) | 0,648 |
| `Garage Area` | 0,640 |
| `Total Bsmt SF` (superficie del sótano) | 0,632 |
| `1st Flr SF` | 0,622 |
| `Year Built` | 0,558 |
| `Full Bath` | 0,546 |

Patrones principales:

- El precio depende sobre todo del tamaño, la calidad y la antigüedad. Varias de las variables más correlacionadas miden casi lo mismo (por ejemplo, `Garage Cars` y `Garage Area`), lo que anticipa problemas de multicolinealidad.
- `SalePrice` tiene una cola larga a la derecha (asimetría de 1,59). Lo mismo pasa con varias superficies, como `Lot Area` (asimetría de 13,2).
- La ubicación pesa: la mediana de precio del barrio más caro es 3,6 veces la del más barato, y 2,4 veces si se compara el precio por pie cuadrado (A11.2).
- El 82 % de las ventas son normales. El 18 % restante son ventas entre familiares, remates y casas en construcción, que no siguen la lógica del mercado (A11.6).
- La mediana anual de precio se mantuvo entre 155.000 y 165.000 USD de 2006 a 2010, aun con la crisis de 2008. El mes y el año de venta casi no se relacionan con el precio (correlaciones de 0,040 y −0,028).

#### Calidad de los datos

- Duplicados: ninguno, ni por fila completa ni por `PID`.
- Nulos: 27 columnas tienen nulos, pero en casi todas el nulo significa que la casa no tiene la característica. `Pool QC` es nulo en el 99,6 % de las casas porque casi ninguna tiene piscina; lo mismo pasa con `Misc Feature` (96,4 %), `Alley` (93,2 %), `Fence` (80,5 %) y `Fireplace Qu` (48,5 %). Se verificó con las columnas numéricas compañeras (por ejemplo, `Pool Area` = 0 cuando `Pool QC` es nulo). El único dato faltante de verdad es `Lot Frontage` (490 nulos, 16,7 %).
- Inconsistencias: `Mas Vnr Type` y `Mas Vnr Area` describen el mismo revestimiento pero tienen distinta cantidad de nulos (1.775 y 23); 7 casas declaran área de revestimiento sin tipo.
- Outliers: el rango intercuartílico (IQR) marca casos en casi todas las variables numéricas, pero la mayoría son características reales (tener piscina, 8 dormitorios, un lote grande). La excepción son 5 casas con más de 4.000 pies² de superficie habitable: tres son preventas de casas nuevas con precios muy bajos para su tamaño y calidad, y las otras dos son las casas más caras del dataset, una de ellas vendida en condición anormal. Se eliminaron, como recomienda el autor del dataset (A5).
- Multicolinealidad: cuatro pares de variables tienen correlación mayor que 0,7. De cada par se eliminó la de menor correlación con el precio o la menos interpretable: `Garage Area`, `Garage Yr Blt`, `TotRms AbvGrd` y `1st Flr SF` (A8).

### 2.3 Preparación de los datos

La preparación tiene dos etapas. La EP1 limpió el dataset y la EP2 lo preparó por familia de modelos.

Limpieza (EP1, A6 a A9):

| Paso | Decisión |
|---|---|
| Nulos de ausencia (14 categóricas) | Categoría `"None"` ("no tiene") |
| `Lot Frontage` | Mediana del barrio, con la mediana global en los 2 barrios sin datos |
| Superficies y baños de garage y sótano | 0 en casas sin garage o sin sótano |
| `Mas Vnr Type` | Moda (`BrkFace`) en las 7 casas con área declarada; `"None"` en el resto |
| `Electrical` | Moda en el único nulo |
| Indicadores binarios | `Tiene_*` para piscina, sótano, garage y chimenea, para separar la existencia de la calidad |
| Identificadores | Se eliminan `Order` y `PID` |
| Redundancia | Se eliminan las 4 variables de los pares con correlación mayor que 0,7 |

Resultado: `data/processed/ames_clean.csv`, con 2.925 casas, 80 columnas y sin nulos.

Preparación por familia de modelos (EP2, secciones 1 a 18). Cada decisión se probó con validación cruzada de 5 folds sobre train, con un criterio escrito antes de ver el resultado:

| Decisión | Resultado de la prueba | Adoptada |
|---|---|---|
| Eliminar filas marcadas por IQR o z-score | El 7,9 % de las casas marcadas por los dos métodos son propiedades reales | No |
| `log1p` en las 5 variables de cola larga (`Lot Area`, `Gr Liv Area`, `Mas Vnr Area`, `Wood Deck SF`, `Open Porch SF`) en los lineales | Corrige la asimetría y baja el MAPE en unos 0,1 puntos | Sí |
| Recortar al percentil 99 las otras superficies | Sube el RMSE en unos 270 USD | No |
| `log1p` o escalado en los árboles | Cambio de 3 USD o menos: un árbol solo usa el orden de los valores | No |
| Excluir las 29 casas de zonas comerciales, industriales o agrícolas | Entrenar con ellas empeora el error en las residenciales en 3 de 4 modelos, y su propio MAPE queda entre 34 % y 44 % | Sí: van a tasación manual |
| Quitar 5 variables casi constantes o redundantes (`Utilities`, `Street`, `Pool QC`, `Pool Area`, `BsmtFin SF 2`) y agrupar categorías con menos de 10 casas | No empeora a ningún modelo y deja menos columnas | Sí |
| Quitar `Sale Condition` y `Sale Type`, que solo se conocen después de vender | Sube el RMSE de los cuatro modelos (481 a 609 USD en Ridge, Lasso y XGBoost) | No: se mantienen y al tasar se asume una venta normal |

Codificación: las ordinales se mapean a números según su orden de calidad; las nominales de baja cardinalidad pasan por one-hot; `Neighborhood`, `Exterior 1st` y `Exterior 2nd`, que tienen muchas categorías, pasan por target encoding. En los lineales, además, las superficies se escalan con `RobustScaler` y el resto con `StandardScaler`.

Sin fuga de datos: el split 80/20 (`random_state=42`) se hace antes de cualquier ajuste. Todo lo que aprende de los datos (target encoding, escalado) está dentro de un `Pipeline` de scikit-learn, que se ajusta de nuevo en cada fold de la validación cruzada. El `TargetEncoder` de scikit-learn codifica cada casa de train sin usar su propio precio (*cross-fitting*). El target se transforma con `log1p` dentro de `TransformedTargetRegressor`, que devuelve las predicciones en dólares.

Además del test real se arma un test con venta normal impuesta: en las 64 casas de test con una condición de venta que no se conoce antes de vender (remates, ventas entre familiares, escrituras especiales) se fija `Normal` / `WD`. Es el escenario más parecido a tasar una casa antes de venderla. Se informa, pero no decide.

Tras excluir las zonas no residenciales quedan 2.314 casas en train y 582 en test.

### 2.4 Modelado

#### Justificación de la selección de modelos supervisados

El problema es de regresión, así que comparamos las tres familias que preseleccionó la EP1: regresión lineal regularizada, bosques aleatorios y gradient boosting.

| Modelo | Familia | Por qué |
|---|---|---|
| Ridge | Lineal con penalización L2 | Línea base interpretable. La penalización controla los coeficientes cuando hay variables correlacionadas |
| Lasso | Lineal con penalización L1 | Igual de interpretable, y además deja en 0 los coeficientes de las variables que no aportan |
| Random Forest | Ensamble de árboles por bagging | Captura relaciones no lineales e interacciones sin especificarlas. Promediar muchos árboles reduce la varianza |
| XGBoost | Ensamble de árboles por boosting | Cada árbol corrige el error de los anteriores, así que muchos árboles chicos suman un modelo flexible |

Los cuatro se entrenan sobre `log1p(SalePrice)`. La auditoría de equidad de la EP1 mostró que así el modelo minimiza el error relativo y deja de favorecer a las casas caras (sección 2.5).

#### Variables finales por modelo

Los cuatro modelos reciben las mismas 79 variables de `ames_clean.csv` y difieren en cómo se codifican:

| | Ridge y Lasso | Random Forest y XGBoost |
|---|---|---|
| Superficies con cola larga | `log1p` y `RobustScaler` | Sin transformar |
| Ordinales (calidades, `Functional`) | Mapeo manual y `StandardScaler` | Mapeo manual |
| Nominales de baja cardinalidad | One-hot (sin la primera categoría) | One-hot |
| `Neighborhood`, `Exterior 1st`, `Exterior 2nd` | Target encoding y `StandardScaler` | Target encoding |
| Indicadores `Tiene_*` | Se mantienen | Se mantienen |
| Variables de la venta | Se mantienen; al tasar, venta normal y `Yr Sold = 2010` | Igual |
| Columnas finales | 138 | 158 |

Lasso deja en 0 los coeficientes de 33 de las 138 columnas y usa 105. Casi todas las que descarta son categorías de variables nominales (tipo de vivienda, techo, fundación, garage), más `Tiene_Piscina` y `BsmtFin Type 2`.

Las variables que más pesan en el modelo final, medidas como cuánto sube el RMSE de test al desordenarlas, son la superficie habitable (`Gr Liv Area`, unos 21.900 USD), la calidad general (`Overall Qual`, 13.700) y la superficie del sótano (`Total Bsmt SF`, 12.800). Siguen el año de construcción, el barrio y el terreno, con entre 3.700 y 5.000 USD.

#### Línea base: los cuatro modelos con parámetros iniciales (EP2)

Validación cruzada de 5 folds sobre train (sección 22):

| Modelo | RMSE validación | R² train | R² validación | Brecha de R² |
|---|---|---|---|---|
| Ridge | 20.152 USD | 0,940 | 0,930 | 1,0 |
| Lasso | 20.206 USD | 0,939 | 0,930 | 0,9 |
| Random Forest | 25.133 USD | 0,985 | 0,891 | 9,3 |
| XGBoost | 22.529 USD | 0,998 | 0,913 | 8,5 |

Random Forest y XGBoost casi memorizan train. En el test su brecha de R² bajó a 6,1 y 6,3 puntos, todavía sobre el máximo de 5, así que solo Ridge y Lasso cumplieron los seis KPI. Ganó Lasso: quedó a 0,04 puntos de R² de Ridge con 33 columnas menos.

#### Optimización de hiperparámetros mediante validación cruzada

Protocolo (sección 28), fijado antes de buscar:

- Mismos datos, folds y métricas de la EP2. Cada configuración se evalúa con el pipeline completo dentro de la validación cruzada, sin fuga.
- El test no se usa en ninguna búsqueda.
- Regla: entre las configuraciones con brecha de R² entre train y validación de hasta 5 puntos, la de menor RMSE de validación.
- Un cambio cuenta como mejora real si baja el RMSE en promedio, en al menos 4 de los 5 folds y por más que la desviación del RMSE entre folds.

Método por modelo:

| Modelo | Búsqueda | Configuraciones evaluadas |
|---|---|---|
| Random Forest | `RandomizedSearchCV` (60 configuraciones), `GridSearchCV` fino alrededor de la mejor y grilla ampliada cuando la mejor quedó en un borde | 359 |
| XGBoost | Igual que Random Forest, sobre 9 hiperparámetros | 467 |
| Ridge | `GridSearchCV` sobre `alpha` | 30 valores |
| Lasso | `GridSearchCV` sobre `alpha` | 30 valores |

Antes de buscar se movió un hiperparámetro a la vez desde la configuración de la EP2 para fijar rangos con sentido (sección 30.2). Después de buscar, las curvas de validación alrededor del valor elegido sirvieron como evidencia de cada valor y como control de que la búsqueda no dejó fuera una zona mejor (sección 33).

Resultado (validación cruzada de 5 folds, sección 37):

| Modelo | RMSE EP2 | RMSE EP3 | Brecha EP2 | Brecha EP3 | ¿Mejora real? |
|---|---|---|---|---|---|
| Ridge | 20.159 USD | 20.123 USD | 1,0 | 1,1 | No (−36 USD) |
| Lasso | 20.199 USD | 20.171 USD | 1,0 | 1,1 | No (−28 USD) |
| Random Forest | 25.152 USD | 25.512 USD | 9,1 | 4,8 | No: cumple la brecha, pero el error sube 361 USD |
| XGBoost | 22.351 USD | 19.809 USD | 8,2 | 3,9 | Sí: −2.542 USD, mejora en los 5 folds |

![Antes y después de la optimización](images/p3_08_antes_despues.png)

Configuración final de cada modelo:

| Modelo | Hiperparámetros | Qué cambió y por qué |
|---|---|---|
| Ridge | `alpha` = 3,86 | Entre 0,36 y 12,7 el RMSE cambia menos de 100 USD: el `alpha` de la EP2 (8,53) es equivalente |
| Lasso | `alpha` = 0,000127 | Equivalente al de la EP2 (0,000174), que usa 105 columnas en vez de 111 |
| Random Forest | 300 árboles, `max_features` 0,4, `min_samples_leaf` 5, `max_samples` 0,7, sin límite de profundidad | Hojas de al menos 5 casas y el 70 % de las casas por árbol limitan cuánto memoriza cada árbol |
| XGBoost | 2.000 árboles de profundidad 2, `learning_rate` 0,05, `subsample` 0,7, `colsample_bytree` 0,5, `min_child_weight` 8, `reg_lambda` 10, `reg_alpha` 0,01, `gamma` 0,01 | La profundidad 6 de la EP2 era demasiada para 2.314 casas. Árboles de profundidad 2, tasa baja y submuestreo bajan a la vez el error y la brecha |

En los dos modelos de árboles el óptimo es una zona plana: en XGBoost, 134 configuraciones quedan a menos de una desviación entre folds de la elegida. Importa caer en la zona correcta (árboles poco profundos, hojas de varias casas, submuestreo) más que el valor exacto (sección 35).

#### Técnicas de ensamble

Se midió el aporte de cuatro técnicas con los mismos 5 folds (secciones 43 a 45):

- Bagging (Random Forest): un árbol del bosque tiene 37.604 USD de RMSE de validación; el promedio de 300 árboles baja a 25.512 USD.
- Boosting (XGBoost): con 1 ronda el modelo predice casi la media (75.971 USD); con 500 rondas llega a 20.892 y con 2.000 a 19.809.
- Votación: el promedio de las predicciones de Lasso y XGBoost, con pesos iguales, tiene 19.239 USD.
- Stacking: un meta-modelo lineal aprende cuánto pesa cada base (45 % Lasso y 55 % XGBoost) y llega a 19.203 USD.

Combinar Lasso y XGBoost funciona porque no se equivocan en las mismas casas: la correlación entre sus residuos es 0,874, y en 76 casas Lasso se equivoca más de 10 % mientras XGBoost se equivoca menos de 5 % (en 59 pasa lo contrario). Agregar Random Forest no ayuda: en el stacking recibe un peso de 3 %.

![Bagging y boosting](images/p4_01_bagging_boosting.png)

Frente a Lasso, ningún ensamble es una mejora real. El stacking le gana en los 5 folds, pero por 967 USD, menos que la desviación entre folds de Lasso (976 USD), y por 0,66 puntos de R² de validación.

#### Aprendizaje no supervisado: K-Means

Para decidir qué hacer con la variable `Neighborhood`, que concentra el sesgo geográfico, agrupamos las casas con K-Means usando 18 atributos físicos, sin el precio, sin el barrio y sin las notas de calidad (A11.3). La silueta fue baja para todos los k probados (0,14 a 0,21): las casas forman un continuo. Con k = 4 los segmentos tienen perfiles claros:

| Segmento | Casas | Precio mediano | Superficie media (pies²) | Año medio de construcción |
|---|---|---|---|---|
| 0 | 1.196 | 127.000 USD | 1.101 | 1953 |
| 1 | 666 | 176.250 USD | 1.728 | 1975 |
| 2 | 789 | 207.500 USD | 1.559 | 1990 |
| 3 | 274 | 287.250 USD | 2.453 | 1988 |

El precio no se usó para formar los grupos, y aun así sus medianas van de 127.000 a 287.250 USD. Los segmentos también reproducen la geografía de Ames: la V de Cramér entre barrio y segmento es 0,51, en promedio el 66 % de las casas de un barrio cae en un mismo segmento, el 92 % de `MeadowV` y el 85 % de `IDOTRR` caen en el segmento más barato, y `NoRidge`, `NridgHt` y `Blmngtn` no tienen ninguna casa ahí.

Este resultado cambió tres decisiones del proyecto:

1. Se conservó `Neighborhood` en todos los modelos. Quitarla no elimina el sesgo geográfico, porque las variables físicas reconstruyen el barrio, y deja sin forma de medirlo.
2. La equidad entre barrios pasó a ser uno de los seis KPI del criterio de salida.
3. Los atributos físicos sirven para identificar una vivienda, lo que limita lo que se logra anonimizando por eliminación de columnas (sección 2.5).

#### Implementación de los modelos

- Cada modelo es un `Pipeline` de scikit-learn (preparación y modelo) dentro de `TransformedTargetRegressor`. Recibe las variables sin codificar y devuelve dólares.
- `construir_modelo_p3(nombre)` construye cualquiera de los cuatro modelos con sus hiperparámetros finales, que se guardan en `models/mejores_params.json`.
- Las búsquedas se guardan en `models/busquedas/` y las validaciones de los ensambles en `models/parte4/`. El notebook las carga si existen, así que no repite horas de cómputo.
- El modelo final se guarda entrenado con todo train en `models/modelo_final.joblib`, con su ficha en `models/modelo_final.json`.
- `tasar(casa)` recibe una casa y devuelve el valor estimado, un rango orientativo, el aporte de cada variable y alertas de revisión manual (sección 2.5).

### 2.5 Evaluación

#### Capacidad de generalización

Se revisó de cuatro formas si el error medido en validación es el que tendrá el modelo con casas nuevas (secciones 46 a 48.1):

| Medición | Lasso (`alpha` EP3) | XGBoost | Lectura |
|---|---|---|---|
| 15 folds nuevos que la búsqueda no vio | +53 USD | +440 USD (2,2 %) | Los lineales no tienen optimismo. XGBoost, con 467 configuraciones probadas, algo |
| Validación cruzada anidada (la búsqueda se repite dentro de cada fold) | 20.158 USD, igual que la validación | 21.001 USD (+1.192) | El resultado de Lasso no depende de cómo se buscó su `alpha`; el de XGBoost sí |
| Curvas de aprendizaje | Train y validación convergen (quedan a 1.458 USD) | Distancia de 7.266 USD y la validación sigue bajando | Lasso no mejoraría con más casas del mismo período; XGBoost sí |
| Test frente a validación | 990 USD menos en test | 2.113 USD menos en test | El orden de los siete candidatos es el mismo en validación y en test |

![Curvas de aprendizaje](images/p4_05_curvas_aprendizaje.png)

La tabla usa el Lasso con el `alpha` de la EP3; el elegido, con el `alpha` de la EP2, da cifras casi iguales (+69 USD con folds nuevos y 933 USD menos en test). En ningún modelo que cumple la brecha hay señales de sobreajuste, y en todos el error de test quedó bajo el de validación: estas 582 casas resultaron algo más fáciles que el promedio, como ya había pasado en la EP2.

#### Evaluación, selección y justificación de la mejor solución

El test se abrió una sola vez, con una lista cerrada de siete candidatos (sección 48):

| Modelo | R² | RMSE | MAE | MAPE | Brecha de R² | Brecha entre barrios | KPI cumplidos |
|---|---|---|---|---|---|---|---|
| Ridge | 0,949 | 19.076 USD | 12.340 USD | 6,74 % | −0,9 | 6,2 | 6 de 6 |
| Lasso (`alpha` EP3) | 0,948 | 19.181 USD | 12.383 USD | 6,77 % | −0,9 | 6,3 | 6 de 6 |
| Lasso (`alpha` EP2) | 0,948 | 19.241 USD | 12.407 USD | 6,77 % | −0,9 | 6,1 | 6 de 6 |
| Random Forest | 0,922 | 23.548 USD | 14.280 USD | 7,94 % | 1,7 | 12,2 | 5 de 6 |
| XGBoost | 0,956 | 17.695 USD | 11.509 USD | 6,47 % | 1,4 | 7,5 | 6 de 6 |
| Votación | 0,956 | 17.682 USD | 11.349 USD | 6,29 % | 0,4 | 5,8 | 6 de 6 |
| Stacking | 0,956 | 17.574 USD | 11.322 USD | 6,28 % | 0,4 | 5,8 | 6 de 6 |

La regla de elección, aplicada en código (sección 49):

1. Cumplen los seis KPI seis de los siete candidatos. Random Forest queda fuera por la equidad entre barrios (12,2 puntos; su peor barrio es `IDOTRR`, con 17,1 % de error).
2. El de menor RMSE de validación es el stacking (19.203 USD).
3. Todos los demás quedan a menos de 1 punto de R² de validación del stacking. Gana el más interpretable: Lasso con el `alpha` de la EP2, que usa 105 columnas.

Modelo elegido: Lasso con `alpha` = 0,000174. Los árboles ya cumplen la brecha en test, pero el mejor ensamble supera a Lasso por 0,66 puntos de R² de validación, menos del punto que exige la regla.

Por qué Lasso y no el stacking, aunque el stacking tiene menos error:

1. La regla se fijó antes de ver los resultados y se aplicó sin cambios. Cambiarla después de ver que el stacking gana sería ajustar el criterio al resultado.
2. La ventaja es consistente pero chica: en test son 1.667 USD de RMSE y 0,5 puntos de MAPE (unos 800 USD en una casa de 160.000), frente a un error mediano del propio Lasso de 8.659 USD.
3. Trazabilidad: Lasso explica cada tasación como la suma de aportes de cada variable. El stacking combina un lineal con 2.000 árboles y necesitaría SHAP, con un desglose aproximado y más difícil de auditar.
4. Robustez: el resultado de Lasso no depende de cómo se buscaron sus hiperparámetros ni del sistema en que se ejecuta. El de XGBoost, que es la mitad del stacking, sí.
5. Equidad con venta normal impuesta: el stacking no la cumple (8,6 puntos frente a un máximo de 8); Lasso queda en 6,2.

KPI del modelo final:

| KPI | Umbral | Test real | Venta normal impuesta |
|---|---|---|---|
| R² | ≥ 0,85 | 0,948 | 0,949 |
| RMSE | ≤ 30.000 USD | 19.241 USD | 19.084 USD |
| MAE | ≤ 20.000 USD | 12.407 USD | 12.462 USD |
| MAPE | ≤ 12 % | 6,77 % | 6,93 % |
| Brecha de R² train-test | ≤ 5 puntos | −0,9 | −1,0 |
| Brecha de MAPE entre barrios | ≤ 8 puntos | 6,1 | 6,2 |

Qué significan estas cifras para el tasador (secciones 26 y 50):

- La mitad de las casas tiene un error menor a 5,3 % del precio, y la mitad, uno menor a 8.659 USD. El 77,8 % tiene un error menor a 10 % y el 96,6 % menor a 20 %. Solo 4 de 582 casas superan el 30 %.
- El error se concentra en los extremos. En el cuartil más barato (hasta 130.625 USD) el MAPE es 8,8 % y el modelo sobreestima un 3,4 %. De las 9 casas de más de 450.000 USD, subestima 8, en promedio un 12,5 %.
- En las ventas anómalas (`Abnorml`) el error sube a 11,2 %, pero esa condición no se conoce al tasar.

![Precio estimado frente al real](images/p4_07_real_vs_predicho.png)

La función `tasar(casa)` convierte el modelo en una herramienta (sección 51). Para una casa típica de `Mitchel` vendida en 160.000 USD, estima 175.624 USD con un rango orientativo de 156.211 a 199.332 USD (el precio real cae dentro), y muestra que la superficie habitable suma 8,3 % al valor y la funcionalidad resta 7,9 %. La casa más cara del test (611.657 USD) queda subestimada en 22,7 %, pero la herramienta la marca para revisión manual por superar 450.000 USD.

#### Sesgos, limitaciones y consideraciones de ética y privacidad

Sesgos medidos en el dataset y medida adoptada (A11 y sección 53):

| Sesgo | Evidencia | Medida |
|---|---|---|
| Representación | 7 de 28 barrios tienen menos de 30 casas; `Landmrk` tiene una | Revisión manual en barrios con pocos datos |
| Histórico o geográfico | Razón de 3,6 a 1 en precio entre barrios; 2,4 a 1 controlando por superficie | Equidad territorial como KPI del criterio de salida |
| Proxy geográfico | Las variables físicas reconstruyen el barrio (V de Cramér de 0,51) | Conservar `Neighborhood` para poder auditar |
| Medición | `Overall Qual` es una nota subjetiva; los atributos físicos explican solo el 64,8 % | Documentar la limitación |
| Temporal | Datos de 2006 a 2010 | El modelo tasa a precios de ese período |
| Selección | El 18 % de las ventas no son de mercado libre | Alcance limitado al valor de mercado en venta normal |
| Asimetría del error | Brecha de 16,9 puntos de MAPE entre barrios con el precio en dólares y de 8,4 con el precio en logaritmo | Entrenar sobre `log1p(SalePrice)` |

La auditoría de equidad (A11.7) explica la última fila: al minimizar el error cuadrático en dólares, un error de 30.000 USD pesa lo mismo en una casa de 300.000 (10 %) que en una de 88.000 (34 %), así que al modelo le conviene acertarle a las casas caras. En escala logarítmica minimiza el error relativo, y la brecha entre barrios baja a la mitad. El modelo final cumple la equidad con 6,1 puntos.

Limitaciones:

- Los precios son de 2006 a 2010: el modelo no sirve sin actualizar para el mercado actual.
- Subestima las casas de más de 450.000 USD y sobreestima el cuartil más barato. Ningún ensamble lo corrigió.
- En las ventas anómalas el error es de 11 % a 16 %, y no se pueden identificar antes de vender.
- Las zonas no residenciales quedan fuera de alcance.
- El rango orientativo de `tasar()` no es un intervalo de confianza formal y es más estrecho de lo real en los extremos.
- Los modelos de árboles dan resultados algo distintos según el sistema operativo. Las conclusiones no dependen de eso, porque Lasso da lo mismo en cualquier sistema.

Privacidad:

- El dataset no tiene nombres ni direcciones. Traía `PID`, el identificador de parcela del catastro, que permite llegar a la dirección y al propietario a través de registros públicos. Se eliminó.
- Queda un riesgo de reidentificación: la combinación de barrio, año de construcción, superficie y habitaciones puede ser única. En `Landmrk` (1 casa) y `GrnHill` (2), saber el barrio equivale a identificar la vivienda.
- El dataset es público y de uso educativo. En un despliegue real con datos actuales aplicarían la Ley 19.628 de Chile o el RGPD europeo: consentimiento informado, limitación de finalidad y derechos de acceso y rectificación.

Ética:

- Quien es tasado por un algoritmo debería poder saber qué factores determinaron el valor. Por eso la regla de elección favorece al modelo interpretable cuando la diferencia de precisión es pequeña.
- El modelo apoya la tasación y no la reemplaza. No debe usarse para decidir por sí solo un crédito hipotecario.
- Subvalorar perjudica al vendedor y sobrevalorar al comprador y al banco. La sobreestimación del segmento más barato afecta a los compradores con menos recursos, y por eso genera una alerta.
- Un modelo desplegado sin auditoría de equidad traslada la desigualdad histórica entre barrios al presente y la presenta como un resultado técnico neutral.

## 3. Conclusiones y recomendaciones para el negocio

Conclusiones:

1. El modelo elegido, Lasso, cumple los seis KPI en los dos escenarios de test con margen: R² de 0,948, MAPE de 6,77 % y una brecha entre barrios de 6,1 puntos.
2. La optimización de hiperparámetros resolvió el sobreajuste de los árboles. XGBoost bajó su RMSE de validación en 2.542 USD y su brecha de 8,2 a 3,9 puntos, y quedó casi empatado con Lasso.
3. Los ensambles mejoran a los árboles y el stacking de Lasso y XGBoost logró el menor error del proyecto (17.574 USD en test). La mejora sobre Lasso es menor que la variación entre folds y que el punto de R² que exige la regla, depende de XGBoost y pierde el desglose de cada tasación.
4. El análisis no supervisado mostró que el barrio está codificado en los atributos físicos de la casa. Por eso el sesgo geográfico se mide como KPI en vez de ocultarse quitando la variable.
5. Tres mediciones independientes (folds nuevos, curvas de aprendizaje y test) confirman que Lasso no rinde peor con casas nuevas.

Recomendaciones:

1. Usar el modelo como valor de partida del perito en viviendas de zonas residenciales, junto con el rango y el desglose de `tasar()`.
2. Exigir revisión manual en los casos con alerta: valor sobre 450.000 USD, cuartil más barato, datos atípicos y zonas no residenciales.
3. Antes de usarlo con precios actuales, reentrenarlo con datos recientes. Mientras tanto, ajustar los valores con un índice de precios de vivienda.
4. Monitorear el error por barrio, en especial en `IDOTRR`, `Edwards`, `BrkSide` y `ClearCr`, y reentrenar una vez al año con las tasaciones y ventas nuevas.
5. Si en el futuro se prioriza la precisión sobre la trazabilidad, el candidato es el stacking de Lasso y XGBoost (1.667 USD menos de RMSE en test), con SHAP para explicar cada tasación y siempre que cumpla la equidad entre barrios con venta normal.
6. Antes de llevarlo a producción, reentrenarlo con train y test juntos (2.896 casas residenciales).

## 4. Estructura del proyecto y reproducibilidad

```
Housing_Prices_ML_EFT/
├── README.md                     Este informe
├── requirements.txt              Versiones exactas de las librerías
├── data/
│   ├── raw/                      Ames_Iowa_Housing_Dataset.csv (datos originales)
│   └── processed/                ames_clean.csv y los conjuntos codificados por modelo
├── notebooks/
│   ├── Housing_Prices_ML_EFT.ipynb          Notebook limpio, sin salidas
│   └── Housing_Prices_ML_EFT_runned.ipynb   El mismo notebook ejecutado en Colab
├── models/
│   ├── busquedas/                Búsquedas de hiperparámetros (EP3)
│   ├── parte4/                   Validaciones de ensambles, folds nuevos, curvas y resultados del test
│   ├── mejores_params.json       Configuración final de cada modelo
│   ├── modelo_final.joblib       Modelo elegido, entrenado
│   └── modelo_final.json         Ficha del modelo: parámetros, métricas y forma de uso
└── images/                       Figuras de las partes 3 y 4
```

Los archivos de `data/processed/`, `models/` e `images/` que no vienen en la carpeta los genera el notebook al ejecutarse.

Ejecución en Google Colab:

1. Subir la carpeta `Housing_Prices_ML_EFT/` a Mi unidad de Google Drive. Lo mínimo es `requirements.txt`, `data/raw/Ames_Iowa_Housing_Dataset.csv` y el notebook.
2. Abrir `notebooks/Housing_Prices_ML_EFT.ipynb` con Colab y ejecutar la primera celda. Monta Google Drive y compara las versiones instaladas con `requirements.txt`. Si no coinciden, las instala y pide reiniciar la sesión.
3. Ejecutar todo (Entorno de ejecución > Ejecutar todas).

Si la carpeta tiene otro nombre, hay que cambiar `CARPETA_DRIVE` en la primera celda. En local se usa un entorno virtual con `pip install -r requirements.txt` y no se monta nada.

Notas:

- Si `models/busquedas/` y `models/parte4/` están en la carpeta, el notebook carga los resultados guardados. Si no están, repite las búsquedas: en la EP3 tardaron 18 minutos con 12 núcleos, y Colab tiene 2.
- Las versiones son las de `requirements.txt` (numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, xgboost 3.4.1, category_encoders 2.13.0). El modelo guardado solo se carga con scikit-learn 1.6.1.
- Las cifras de este informe son las de la ejecución en Colab. Las búsquedas y las validaciones de la parte 4 se calcularon en la EP3 en Windows. Ridge y Lasso dan lo mismo en los dos sistemas; Random Forest, XGBoost y los ensambles cambian algunos dólares. El modelo elegido es el mismo.
- Para usar el modelo guardado: `joblib.load('models/modelo_final.joblib')`, con las clases propias del pipeline ya definidas (por ejemplo, `MapeoOrdinal`). Predice sobre las 79 variables sin codificar, después de imponer la venta normal y `Yr Sold = 2010`.

## Referencias

- Bergstra, J. y Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. *Journal of Machine Learning Research*, 13, 281-305.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.
- Chen, T. y Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785-794.
- De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3).
- Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *The Annals of Statistics*, 29(5), 1189-1232.
- Friedman, J. H. (2002). Stochastic Gradient Boosting. *Computational Statistics & Data Analysis*, 38(4), 367-378.
