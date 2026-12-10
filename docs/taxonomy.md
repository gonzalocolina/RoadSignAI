# Taxonomía DGT 2025 (v1)

Lista operativa de las 41 clases. Fuente normativa: Real Decreto 465/2025, Catálogo oficial de señales de la circulación. Los pictogramas de train proceden de GTSDB/GTSRB (Vienna Convention) mapeados a estos códigos.

| id | clave | código | nombre en español | familia | id GTSDB |
|---:|---|---|---|---|---:|
| 0 | R-301_20 | R-301 | Velocidad máxima 20 | prohibitory | 0 |
| 1 | R-301_30 | R-301 | Velocidad máxima 30 | prohibitory | 1 |
| 2 | R-301_50 | R-301 | Velocidad máxima 50 | prohibitory | 2 |
| 3 | R-301_60 | R-301 | Velocidad máxima 60 | prohibitory | 3 |
| 4 | R-301_70 | R-301 | Velocidad máxima 70 | prohibitory | 4 |
| 5 | R-301_80 | R-301 | Velocidad máxima 80 | prohibitory | 5 |
| 6 | R-501_80 | R-501 | Fin de velocidad máxima 80 | restriction_end | 6 |
| 7 | R-301_100 | R-301 | Velocidad máxima 100 | prohibitory | 7 |
| 8 | R-301_120 | R-301 | Velocidad máxima 120 | prohibitory | 8 |
| 9 | R-305 | R-305 | Adelantamiento prohibido | prohibitory | 9 |
| 10 | R-306 | R-306 | Adelantamiento prohibido para camiones | prohibitory | 10 |
| 11 | P-1 | P-1 | Intersección con prioridad | warning | 11 |
| 12 | R-3 | R-3 | Calzada con prioridad | priority | 12 |
| 13 | R-1 | R-1 | Ceda el paso | priority | 13 |
| 14 | R-2 | R-2 | Stop | priority | 14 |
| 15 | R-100 | R-100 | Circulación prohibida | prohibitory | 15 |
| 16 | R-101 | R-101 | Entrada prohibida | prohibitory | 17 |
| 17 | P-50 | P-50 | Otros peligros | warning | 18 |
| 18 | P-13b | P-13b | Curva peligrosa a la izquierda | warning | 19 |
| 19 | P-13a | P-13a | Curva peligrosa a la derecha | warning | 20 |
| 20 | P-14b | P-14b | Curvas peligrosas hacia la izquierda | warning | 21 |
| 21 | P-15 | P-15 | Perfil irregular | warning | 22 |
| 22 | P-19 | P-19 | Pavimento deslizante | warning | 23 |
| 23 | P-17a | P-17a | Estrechamiento de calzada por la derecha | warning | 24 |
| 24 | P-18 | P-18 | Obras | warning | 25 |
| 25 | P-3 | P-3 | Semáforos | warning | 26 |
| 26 | P-20a | P-20a | Peatones | warning | 27 |
| 27 | P-21a | P-21a | Niños | warning | 28 |
| 28 | P-22b | P-22b | Ciclistas | warning | 29 |
| 29 | R-500 | R-500 | Fin de prohibiciones | restriction_end | 32 |
| 30 | R-400_right | R-400 | Sentido obligatorio a la derecha | mandatory | 33 |
| 31 | R-400_left | R-400 | Sentido obligatorio a la izquierda | mandatory | 34 |
| 32 | R-400_ahead | R-400 | Sentido obligatorio de frente | mandatory | 35 |
| 33 | R-401 | R-401 | Paso obligatorio por la derecha | mandatory | 38 |
| 34 | R-402 | R-402 | Sentido obligatorio en glorieta | mandatory | 40 |
| 35 | R-502 | R-502 | Fin de la prohibición de adelantamiento | restriction_end | 41 |
| 36 | R-301_90 | R-301 | Velocidad máxima 90 | prohibitory | — |
| 37 | R-301_40 | R-301 | Velocidad máxima 40 | prohibitory | — |
| 38 | S-13 | S-13 | Paso para peatones | indication | — |
| 39 | R-303 | R-303 | Giro a la izquierda prohibido | prohibitory | — |
| 40 | P-4 | P-4 | Intersección con circulación giratoria | warning | — |

R-301 90 (id 36) no existe en GTSDB/GTSRB; se añadió después de v1 porque es habitual en vía española y el detector lo leía como 80. Solo hay ejemplos sintéticos y de dashcam. Va al final de la lista para que los ids 0–35 de los pesos v1 sigan siendo válidos.

R-301 40 (id 37) se añadió el 2026-11-19: es la señal más repetida en las fotos españolas de la UAH (37) y DFG trae 179. GTSDB no la tiene. Antes se borraba de DFG como «parecida a una nuestra».

S-13 (id 38) y R-303 (id 39) se añadieron el mismo día tras revisar el test UAH, donde son de las señales fuera de taxonomía más vistas. DFG las trae como III-6 (297) y II-26 (61); en GTSDB train/val se etiquetaron a mano los pasos de peatones alemanes (señal 350, idéntica). El test oficial de GTSDB no se toca.

P-4 (id 40) se añadió el 2026-12-10: en el vídeo de la demo el detector llamaba «P-18 Obras» a una señal de glorieta porque nunca la había visto (DFG I-30 se borraba como «parecida a una nuestra»). Datos: DFG I-30 (30 train, 12 val), 11 glorietas que estaban borradas en UAH (5 train, 6 test) y sintéticos del SVG español. Los ids 0–39 no cambian.

### Códigos corregidos (2026-11-18)

Cuatro claves estaban mal en v1. Los **ids no cambian**, así que los pesos v1 siguen sirviendo; solo cambian el nombre y el pictograma sintético. Se comprobó comparando a ojo los recortes reales de GTSDB y DFG con los SVG españoles:

| id | antes | ahora | por qué |
|---:|---|---|---|
| 20 | P-14 | **P-14b** | GTSDB 21 es la doble curva que empieza a la izquierda; el SVG usado era P-14a (espejo) |
| 23 | P-17 | **P-17a** | GTSDB 24 estrecha solo por la derecha; P-17 es por ambos lados |
| 34 | R-403 | **R-402** | GTSDB 40 es la glorieta (R-402). R-403 es «únicas direcciones permitidas», que además era el SVG sintético: el modelo recibía dos señales distintas con la misma etiqueta |
| 35 | R-506 | **R-502** | GTSDB 41 es fin de prohibición de adelantar (R-502). R-506 es fin de velocidad mínima (disco azul), que era el SVG sintético |

Pictogramas sintéticos: SVG reales de Commons, varias variantes por clase cuando en carretera española conviven diseños (Stop 1992/2023, obras blanca/amarilla, flecha recta/curva en R-400, R-502 de 1985 y actual, niños y ciclistas antiguos y 2023). Lista en `COMMONS_FILES` de `src/roadsignai/data/sign_svg.py`.

Etiqueta en overlay: `R-301 50 — Velocidad máxima`.

Archivo canónico: `configs/taxonomy.yaml`.
