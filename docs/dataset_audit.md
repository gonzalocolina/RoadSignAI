# Auditoría del dataset (2026-11-18)

El modelo detecta señales **españolas** (catálogo DGT). GTSDB y DFG aportan fotos reales de señales Viena con equivalente español; los sintéticos aportan el diseño español exacto. Esta auditoría revisó tamaño, etiquetas, pictogramas y forma de medir, y dejó cambios reproducibles en el pipeline.

Scripts: `scripts/dataset_stats.py` (cifras de abajo, en `outputs/metrics/dataset_stats.json`), `roadsignai eval --bootstrap` (intervalos).

## 1. Qué se encontró

### Tamaño

| | imágenes | cajas | clases con ≥1 caja |
|---|---:|---:|---:|
| GTSDB train | 500 | 741 | 36 / 37 |
| GTSDB val | 100 | **69** | **20 / 37** |
| GTSDB test | 300 | 349 | 31 / 37 |

- 15 clases con < 10 ejemplos en train (P-13b 2, P-17a 2, P-20a 3, R-500 3, R-301_20 4, P-22b 4, R-502 6…). R-301_90: 0.
- Las clases con peor AP en test (P-22b 0.03, R-502 0.07, P-17a 0.07, P-21a 0.15, P-15 0.20) son justo las de menos datos.
- **42 % de las cajas de train miden < 16 px** cuando la imagen se lleva a 640. AP small 0.49 frente a 0.79 en large.
- GTSRB: 36 000 recortes pero solo ~1 214 señales físicas (tracks de ~30 fotogramas). Sin R-301_90.

### Ruido de medida

`yolo11s_mc_640` en GTSDB test: **mAP50 0.626, IC 95 % [0.598, 0.709]**; mAP50-95 0.501 [0.481, 0.575] (1000 remuestreos de imágenes). 14 de las 31 clases del test tienen ≤ 5 instancias, y el mAP las promedia con el mismo peso que a R-1. Diferencias de ±0.05 entre modelos no son distinguibles con este test. El intervalo no es simétrico: un remuestreo puede quedarse sin una clase rara (que suele tener AP bajo) y entonces la media sube.

El val de 69 cajas y 20 clases elegía `best.pt` casi al azar.

### Etiquetas reales (GTSDB)

Se pasaron el detector v1 y el clasificador GTSRB (98 % en su test) por las 900 imágenes y se revisó a ojo cada discrepancia:

- 9 desacuerdos de clase: casi todos errores del clasificador en recortes de 18–30 px. Ninguno se corrigió.
- **4 señales sin etiqueta** en train/val (R-400 frente en 00092, R-1 en 00096, R-301 50 en 00143, P-18 en 00544-val) y **1 caja duplicada** (00340). El resto de detecciones sin etiqueta eran señales fuera de la taxonomía (prohibido aparcar, paso de peatones S-13, semáforos), un logo de banco o la trasera de una señal.
- **40 señales de clases descartadas** (hielo, animales, >3,5 t, frente o derecha/izquierda, paso obligatorio izquierda, fin de adelantamiento camiones) en 30 imágenes de train se dejaban **sin etiqueta**: enseñaban que esas señales son fondo, y luego en test el detector confundía el triángulo de hielo con P-19/P-13b.

### Pictogramas sintéticos

- **R-506** era el SVG de «fin de velocidad mínima» (disco azul). La señal real de esa clase (GTSDB 41) es **fin de prohibición de adelantar = R-502**.
- **R-403** era «únicas direcciones permitidas». La real (GTSDB 40) es la **glorieta = R-402**. Además el SVG coincidía con una clase descartada.
- **P-14** usaba P-14a; GTSDB 21 es la doble curva que empieza a la izquierda (**P-14b**). **P-17** era estrechamiento por ambos lados; GTSDB 24 estrecha por la derecha (**P-17a**).
- 16 de 37 clases usaban una miniatura PNG en vez del SVG, y el SVG de P-14 no se podía rasterizar (entidades de Illustrator).
- Todo se renderizaba cuadrado: los triángulos salían estirados.
- Tamaños: 0 % de sintéticos < 28 px (real 24 %), 67 % > 64 px (real 16 %), 33 % > 140 px (real 0 %).
- 200 imágenes por clase para todas: 7 400 sintéticas frente a 500 reales (94 % del train), igual para R-301_50 (59 reales) que para P-13b (2).
- De 28 fotos de fondo, solo 5 eran carreteras (las demás: hamburguesa, Vía Láctea, playas…). Señales flotando sin poste.
- Nada estaba generado: `dgt_augmented.yaml` apuntaba a carpetas inexistentes.

## 2. Qué se cambió

| # | cambio | dónde |
|---|---|---|
| 1 | Códigos corregidos (R-402, R-502, P-14b, P-17a; mismos ids) | `configs/taxonomy.yaml`, [`taxonomy.md`](taxonomy.md#códigos-corregidos-2026-11-18) |
| 1 | Solo SVG reales de Commons, con variantes españolas (Stop 1992/2023, obras blanca/amarilla, R-400 recta/curva, R-502 1985/actual, niños y ciclistas antiguo/2023); proporciones respetadas; entidades de Illustrator resueltas; descarga con *backoff* | `src/roadsignai/data/sign_svg.py`, `data/signs/catalog/` |
| 1 | Tamaño y posición muestreados de las cajas reales; render a 2× y reducción con antialiasing; poste; nunca tapan una señal real; cada clase se completa hasta 60 instancias (mín. 10 sintéticas); solo 4 fotos de carretera | `src/roadsignai/data/synthetic.py` |
| 2 | Señales de clases descartadas borradas con inpainting en train/val (sin tocar las etiquetadas del mismo poste) | `configs/data/gtsdb_corrections.yaml`, `src/roadsignai/data/gtsdb.py` |
| 3 | 4 cajas añadidas, 1 duplicada quitada (nunca en test) | `configs/data/gtsdb_corrections.yaml` |
| 4 | `eval --bootstrap N`: IC 95 % calculado dentro del validador de Ultralytics (mismo número que `val`) | `src/roadsignai/eval/bootstrap.py` |
| 4 | `train --folds all`: validación cruzada por bloques de 100 sobre GTSDB 0–599; descarta sintéticas cuyo fondo está en el bloque de val | `src/roadsignai/data/folds.py`, `training/detect.py` |
| 5 | DFG (Eslovenia, 6 957 fotos reales): 30 categorías mapeadas a mano al catálogo español; las parecidas no mapeadas se borran; DFG test entra en val | `src/roadsignai/data/dfg.py`, `dgt_augmented_dfg.yaml` |
| 5 | `extract-frames`: fotogramas de dashcam propia para un test español etiquetado a mano | `src/roadsignai/data/spain_frames.py` |

## 3. Resultado

| | imágenes | cajas | clases | < 16 px a 640 |
|---|---:|---:|---:|---:|
| GTSDB train (corregido) | 500 | 743 | 36 | 314 |
| GTSDB val (corregido) | 100 | 70 | 20 | 30 |
| GTSDB test (sin cambios) | 300 | 349 | 31 | 134 |
| DFG train | 5 254 | 2 631 | 29 | 885 |
| DFG val | 1 703 | 870 | 29 | 286 |
| sintéticas | 1 490 | 3 976 (1 839 pegadas + 2 137 reales del fondo GTSDB) | 37 | 1 612 |

- Sintéticas: 1 490 imágenes (antes 7 400), unas 3× las reales en vez de 15×. Reparto por tamaño a 640 px de todas sus cajas: 41 % < 16 px, 45 % 16–32, 14 % 32–64 (GTSDB train: 42 / 44 / 13 %). Más copias para las clases sin datos (R-301_90 60, P-17a 58, P-13b 58) y pocas para las frecuentes (R-401 13, R-1 10).
- Val con DFG: **986 cajas en 31 clases** en vez de 70 en 20 (cifras tras la segunda ronda).
- Cajas reales de train por clase (GTSDB + DFG): ver `outputs/metrics/dataset_stats.json`. Sin DFG, las clases raras dependen de los sintéticos.

## 4. Qué falta

- **Un test español.** GTSDB test es alemán y DFG es esloveno. `extract-frames` prepara fotogramas; hay que etiquetarlos a mano (un vídeo entero por split).
- **R-301 80/100/120, R-306, R-501_80, P-20a, R-301_20, R-301_90** no tienen ejemplos en DFG: siguen dependiendo de GTSDB + sintéticos.
- DFG es **CC BY-NC-SA**: pesos entrenados con él, solo no comerciales y con atribución. Por eso va en un yaml aparte.
- No se ha reentrenado: el efecto de estos cambios en mAP está por medir (`yolo11s_mc_aug`, `yolo11s_mc_aug_dfg`, con `--bootstrap`).

## 5. Segunda ronda (2026-11-19)

### Datos españoles reales: UAH

El único material español real y descargable que se encontró es el *GRAM Traffic Signs UAH Dataset* de la Universidad de Alcalá: 615 fotos (580 únicas; 35 copias exactas se descartan) de carreteras y pueblos españoles, publicadas **sin anotaciones**. Se etiquetaron aquí:

1. Candidatos del detector v1 (`yolo11s_mc_640` + `yolo11n_generic_640`, a 1280 px, conf 0.08): 1 273, revisados uno a uno en recortes.
2. El detector no veía dos cosas: señales muy grandes (a menos de 10 m) y la **señalización temporal de fondo amarillo** (obras), que no existe en GTSDB. Se añadieron propuestas por color (rojo/azul/amarillo) y forma (círculo, triángulo, rombo, octógono); 247 pasaron un filtro y se revisaron igual.
3. Los casos dudosos (doble curva a izquierda o derecha, estrechamiento por un lado o por ambos) se compararon con los SVG españoles en ampliación y por correlación con el SVG y su espejo.

Resultado (`configs/data/uah_labels.json`): **649 cajas en 33 clases**, más 465 señales borradas (fuera de la taxonomía o ilegibles), con 171 fotos sin ninguna señal nuestra. Reparto por categoría de la propia UAH (Illumination, Shadows, Cluster…), nunca por foto:

| | fotos | cajas |
|---|---:|---:|
| UAH train | 359 | 367 |
| UAH **test español** | 221 | 282 |

Entre train y test, como mucho 1–3 de las 282 señales de test podrían ser la misma señal física que una de train (similitud de recortes > 0.92). Puede faltar alguna señal no detectada por ninguno de los dos métodos (blancas sin color, muy pequeñas).

### R-301 40

La señal más repetida en la UAH (37) no estaba en la taxonomía, y DFG trae 179 que se estaban **borrando**. Se añade como id 37 (al final: los ids de los pesos v1 no cambian).

### GTSRB y GTSDB test comparten señales

GTSRB (clasificador de la arquitectura B) y GTSDB vienen de las mismas grabaciones. Comparando cada señal del test de GTSDB con cada *track* de GTSRB de su clase (rasgos de MobileNetV3 ImageNet, `scripts/check_gtsrb_overlap.py`), 127 tracks tienen similitud ≥ 0.95 con una señal de test, y a ojo hay señales idénticas (mismo poste, misma luz, mismo fondo) en todo el rango por encima de ~0.85. No hay umbral que separe «misma señal» de «misma clase», así que:

- el 98 % del clasificador y el **recall 0.95 de dos etapas en GTSDB test están inflados** (marcado en `results.md`, `README.md`, `conclusions.md`);
- GTSRB **no** se usa para crear datos de detección (p. ej. pegando sus recortes como sintéticos), porque metería el test en train.

La hoja de pares la regenera `scripts/check_gtsrb_overlap.py` en local y no se versiona: son recortes de GTSRB y GTSDB.

### Resto de candidatos revisados y descartados

- **LSITSD** (UC3M): mezcla GTSDB + BTSD + Tsinghua; enlace «se publicará pronto».
- **European Traffic Signs** (citlag): clasificación, sin España, bajo petición.
- **Mapillary MTSD**: CC BY-NC-SA y registro; queda como siguiente fuente grande si se acepta la licencia NC.
- **Swedish Traffic Signs** (Linköping): sin licencia explícita; señales suecas con colores distintos (fondo amarillo en peligro).

### Errores de etiqueta encontrados al cruzar con el clasificador

Cada caja ≥ 20 px de DFG y de UAH se pasó por el clasificador GTSRB; los desacuerdos repetidos se miraron a ojo y se midieron contra el SVG español y su espejo.

- **DFG: curvas cambiadas.** I-1 es la curva a la **izquierda** (P-13b) e I-1.1 a la derecha (P-13a); el mapeo de la primera ronda los tenía al revés (54 de 55 imágenes de referencia de I-1 se parecen al SVG de P-13b). Corregido: ~100 cajas de train y val cambian de clase.
- **UAH: dirección de curva.** 16 curvas etiquetadas P-13a eran P-13b; 10 demasiado ambiguas se borran; 2 cajas marcaban el panel azul «70» de debajo en vez del triángulo.
- El resto de desacuerdos frecuentes (R-400 derecha vs R-401, niños vs ciclistas, 60 vs 80, glorieta vs 100, límites amarillos de obras) son **fallos del clasificador**: las etiquetas eran correctas. Los discos amarillos con franjas son TR-500 (fin de prohibiciones en obras), etiquetados R-500.

### Cajas reales de train por clase (GTSDB + UAH + DFG)

Por debajo de 40 quedan R-301_20 (7), R-501_80 (17), R-301_100 (38), P-20a (3), R-400_left (30) y R-301_90 (1): dependen de los sintéticos. Detalle en `outputs/metrics/dataset_stats.json`.

### Señales sin etiquetar (2026-11-19)

El detector v1 se pasó a 1280 px por GTSDB train+val (600 imágenes), UAH train+test (580), 400 de DFG train y 300 sintéticas. Las 110 detecciones con confianza ≥ 0,35 que no coincidían con ninguna etiqueta se miraron a ojo, a tamaño nativo:

| fuente | imágenes | detecciones sin etiqueta | señales reales sin etiquetar |
|---|---:|---:|---:|
| GTSDB train+val | 600 | 41 | 4 |
| UAH | 580 | 22 | 0 |
| DFG (muestra) | 400 | 37 | 5 (1 dudosa: trasera de ceda el paso) |
| sintéticas (muestra) | 300 | 10 | 0 |

El resto eran farolas, semáforos, logotipos, traseras de señales, señales < 16 px (GTSDB no las etiqueta) o señales fuera de la taxonomía, que deben quedarse sin etiqueta. Todas las que faltaban son pequeñas (17–40 px en la imagen original). La tasa es de ~1 % de las cajas en GTSDB y de ~2 % en DFG, aunque es una cota inferior: el v1 solo encuentra lo que sabe ver.

Corregido: 4 entradas nuevas en `configs/data/gtsdb_corrections.yaml` (un sentido obligatorio a la izquierda, que se borra por estar fuera de la taxonomía, 2 ceda el paso y 1 dirección prohibida) y un fichero nuevo, `configs/data/dfg_corrections.yaml`, con 3 añadidas (2 R-1, 1 R-2) y 2 borradas (triángulo ilegible, prohibición para vehículos de motor). Los sintéticos se regeneraron porque usan GTSDB train como fondo.

Para revisar a mano el test español: `python scripts/make_uah_review.py` genera `outputs/review/uah_test_review.html` (local, sin publicar; la UAH no tiene licencia).

### Revisión del test UAH (2026-11-19)

Las 221 imágenes se revisaron una a una: 43 el usuario y 178 subagentes Haiku. Los 64 cambios de Haiku que tocaban etiquetas de la taxonomía se volvieron a comprobar a ojo, y se descartaron o corrigieron 15. Se aplican con `scripts/apply_uah_review.py`. Resultado: test de 282 a 320 cajas. 7 fotos de Cluster no tenían ninguna etiqueta pese a tener señales grandes; 3 curvas estaban etiquetadas P-19; 19 zonas borradas eran señales legibles de la taxonomía. Las señales fuera de la taxonomía que más aparecen son S-22, S-13, R-303 y P-17. El train de la UAH se etiquetó igual y probablemente tiene los mismos huecos.

### Train UAH revisado, S-13 y R-303 (2026-11-19)

Las 359 fotos de train UAH se revisaron con 36 subagentes Haiku. Sus 94 cambios en clases de la taxonomía se comprobaron a ojo: se descartaron 18 y se corrigieron 2. Resultado: 38 señales que faltaban (muchas STOP, R-502, R-101 y ceda el paso grandes), 23 cajas desplazadas redibujadas y 86 señales fuera de la taxonomía que pasan a borrarse (sobre todo R-308). Train UAH pasa de 367 a 413 cajas y test de 320 a 329.

S-13 (paso de peatones) y R-303 (giro a la izquierda prohibido) entran como ids 38-39: DFG III-6 / II-26, 8 pasos de peatones etiquetados a mano en GTSDB train/val (`add_taxonomy` en `gtsdb_corrections.yaml`) y las zonas borradas de UAH que el revisor marcó con ese código.
