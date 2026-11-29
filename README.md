# Proyecto RecSys — Recomendación de notas a evaluadores en Community Notes (X)

IIC3633 Sistemas Recomendadores, 2026-2 · Grupo 8 (Sebastián Barría, Antonia Parra, Jeremías Tapia).

> **In English.** Most Community Notes never reach a status (*Needs More Ratings*) because X requires
> agreement between raters who usually disagree (*bridging*). We frame "which pending note to show to each
> rater" as a multi-objective active recommendation problem that trades off **affinity** (will the rater
> rate it?) against **value for consensus** (how much does the vote help decide the note?). Everything is
> evaluated offline with a temporal split on the public Community Notes data (Jan–Jun 2025).

Problema: la mayoría de las notas de Community Notes nunca llega a una decisión
(*Needs More Ratings*), porque X exige acuerdo entre evaluadores que normalmente discrepan
(*bridging*). Planteamos qué nota pendiente mostrarle a cada evaluador como un problema de
recomendación activa multiobjetivo, que combina dos términos:

- **Afinidad:** la probabilidad de que el evaluador evalúe la nota (modelo LTR).
- **Valor para el consenso:** cuánto ayuda su voto a decidir la nota (riesgo de decisión × reducción de
  la incertidumbre del intercepto de la nota en el modelo de X).

## 1. Datos

Son los datos públicos de Community Notes:
<https://communitynotes.x.com/guide/en/under-the-hood/download-data> (en X:
`x.com/i/communitynotes/download-data`, con la sesión iniciada).

Descarguen **todos** los zip de notas (*notes*), evaluaciones (*ratings*) e historial de
estados (*note status history*) y déjenlos, sin descomprimir, en `data/raw/`. La carpeta
`data/` no se sube al repositorio (`.gitignore`).

Usamos las notas creadas entre enero y junio de 2025 (UTC) con todas sus evaluaciones. Se
dividen por mes de creación de la nota: train de enero a abril y test de mayo a junio.

## 2. Instalación

```
pip install -U polars numpy scipy scikit-learn matplotlib
pip install sentence-transformers      # solo para embeddings.py
```

## 3. Orden de ejecución

| # | Script | Qué hace | Salidas principales |
|---|---|---|---|
| 1 | `preparar_datos.py` | Filtra la ventana ene–jun 2025 desde los zip y la guarda en Parquet | `data/subset/` |
| 2 | `analisis_descriptivo.py` | Análisis descriptivo (H1) | `tablas/resumen.csv`, `figuras/fig1`–`fig5` |
| 3 | `split_data.py` | Split temporal por nota: train ene–abr, test may–jun | `data/split/{train,test}/` |
| 4 | `baselines.py` | Baselines de H1: Random, Most Popular hasta t, Content-based TF-IDF | `tablas/baselines.csv` |
| 5 | `postura.py` | Modelo de X (factorización matricial con intercepto) entrenado solo con datos anteriores a test: postura f_u de cada evaluador, parámetros de regularización y umbral "Útil" calibrado | `data/midterm/postura_*`, `tablas/postura_validacion*.csv`, `figuras/fig6_postura.png` |
| 6 | `embeddings.py` | Embeddings multilingües del texto de las notas (~1 h en CPU; guarda por partes y retoma) | `data/midterm/embeddings.npy` |
| 6b | `unir_embeddings.py` | *(solo si los embeddings se calcularon por partes en otro equipo)* une las partes | `data/midterm/embeddings.npy` |
| 7 | `midterm.py` | Experimento principal: baselines, LTR, término de consenso, recomendador activo (usa `activo.py`) y desglose por escritura | ver sección 6 |
| 8 | `generar_tex_activo.py` | Genera macros y tablas LaTeX del informe a partir de `tablas/` (y verifica las frases del texto) | `numeros_activo.tex`, `tabla_activo_*.tex` |
| — | `rehacer_figuras_activo.py` | Rehace fig8/fig9 desde las tablas sin volver a correr `midterm.py` | `figuras/fig8*`, `figuras/fig9*` |
| 9 | `figuras_poster.py` | Figuras, tabla y cifras del póster (en inglés) desde `tablas/`; después se compila `poster/poster.tex` con pdfLaTeX | `poster/fig_*.pdf`, `poster/tabla_poster.tex`, `poster/numeros_poster.tex` |

`activo.py` no se ejecuta solo: es el módulo del recomendador activo que importa `midterm.py`.

Prueba rápida de `midterm.py`: `python midterm.py --max-events 20000 --max-val-events 10000`.
Corrida completa (la de los informes): `python midterm.py`.

## 4. Protocolo de evaluación

Es el mismo en `baselines.py` y `midterm.py`:

- **Evento:** una evaluación (u, n, t) de una nota de test. La pregunta es: dado el evaluador
  u en el instante t, ¿qué nota pendiente le mostramos?
- **Relevante:** la nota n que el evaluador efectivamente evaluó. Cuenta **cualquier
  valoración** (útil, algo útil o no útil), porque cualquier voto ayuda a decidir la nota.
- **Candidatas en t:** notas creadas en las últimas 24 h, todavía sin decisión
  (Útil o No útil) en t y no evaluadas antes por u (mediana ≈ 1.700 candidatas por evento).
- **Evaluadores:** los que tienen al menos 10 evaluaciones en train, con hasta 3 eventos por
  evaluador y 100 mil eventos en total.
- **Eventos perdidos por nota ya decidida:** se reportan en `tablas/midterm_protocolo.csv`.
- **Datos para entrenar y elegir:** el LTR se entrena con eventos de abril (último mes de train);
  1 de cada 10 de esos eventos se reserva (no se usa para entrenar) y con ellos se eligen los
  parámetros del recomendador activo. **Test (mayo–junio) no se usa para elegir nada.**

**Métricas** (K = 5, 10, 20; IC 95 % por bootstrap sobre evaluadores):
- Recall@K (tasa de acierto, porque hay un único relevante) y NDCG@K.
- Cobertura@K: fracción de las notas candidatas distintas que aparecen en algún top-K.
- AporteMinoria@K: % del top-K en que el evaluador está del lado (según el signo de f_u) con
  menos evaluaciones previas en esa nota (empate = 0,5). Random ≈ 0,5.
- ReduccionVar@K (ΔVar): reducción de la varianza del intercepto de la nota que produciría su voto.
- ValorDecision@K (V): riesgo de decisión × reducción relativa de varianza (ver abajo).
- La fila **observado** mide lo mismo sobre la nota que el evaluador realmente evaluó (el flujo actual de X).
- `tablas/recall_por_escritura.csv`: Recall/NDCG por escritura de la nota evaluada (latina, no latina,
  japonesa, árabe, …) para comparar TF-IDF, embeddings y LTR.

## 5. Modelos

**Baselines**
- **Random**, **Most Popular** (evaluaciones de la nota antes de t) y **Content-based TF-IDF**
  (coseno entre la nota y el perfil del evaluador). Son los baselines de H1.
- **Content-emb:** igual que Content-based pero con embeddings multilingües
  (`paraphrase-multilingual-MiniLM-L12-v2`), para ver si corrigen la debilidad de TF-IDF en escrituras no latinas.
- **LTR (entrenado):** HistGradientBoosting sobre 7 atributos de la nota y del evaluador:
  popularidad hasta t, popularidad en la última hora, edad de la nota, similitud TF-IDF y de
  embeddings con el historial del evaluador, coincidencia de escritura y tamaño del historial.
  Puede puntuar notas nuevas (no usa ids).

**Término de consenso**
- **ΔVar:** reducción de la varianza del intercepto b_n del modelo de X si el evaluador vota,
  en forma cerrada con Sherman–Morrison (inspirado en el active learning de Rubens & Sugiyama, 2007).
  Es mayor cuando el evaluador está del lado que le falta a la nota (bridging).
- **V (valor de decisión, `activo.py`):** `V(u,n) = riesgo(n) × ΔVar(u,n) / Var(b_n)`, donde riesgo(n) es la
  probabilidad, bajo la posterior de la nota, de que su estado final (Útil / No útil / sin decidir) difiera del
  que daría la estimación actual. Anula el valor de notas que ya están claramente decididas o que no pueden decidirse.

**Recomendador activo (`activo.py`)** — tres reglas para combinar afinidad y valor, cada una con un parámetro
que va de "solo afinidad" (LTR) a "solo valor" (V):
- **EV (utilidad esperada):** `log q(n|u) + β · log(V + ε)`, con `q = softmax(T · logit p_LTR)` sobre las candidatas.
  β = 0 es el LTR; β = 1 es la utilidad esperada P(vota) × V.
- **Recorte:** se toman las M notas de mayor afinidad y dentro de ese grupo se ordena por V
  (M = K es el LTR; M = todas es V puro).
- **Percentiles (regla de H2):** `λ · pct(LTR) + (1 − λ) · pct(ΔVar)`.

**Elección del parámetro (solo con los eventos de validación reservados, nunca con test).**
Se reportan dos criterios fijados de antemano:
- **Criterio A — afinidad primero** (`activo_ev`, `activo_recorte`, `activo_pct`): máximo V@10 sujeto a
  Recall@10 ≥ 0,9 × Recall@10 del LTR.
- **Criterio B — consenso primero** (`activo_ev_c`, `activo_recorte_c`, `activo_pct_c`): máximo Recall@10 sujeto a
  que el top-10 no empeore el consenso respecto de una asignación aleatoria: AporteMinoria@10 ≥ Random y V@10 ≥ Random.
  ΔVar no se exige porque Random lo maximiza artificialmente (elige notas casi sin votos, que nadie elegiría).
- `tablas/activo_sensibilidad.csv` muestra qué se elegiría con otras tolerancias (0,8–0,95) y exigencias.

Opciones útiles de `midterm.py`: `--tol-afinidad`, `--metricas-consenso aporte valor`, `--betas`, `--recortes`,
`--sin-embeddings`, `--sin-activo`, `--bootstrap`, `--max-events`.

## 6. Salidas de `midterm.py`

| Archivo | Contenido |
|---|---|
| `tablas/midterm_resultados.csv` | todas las métricas (con IC) por modelo y K |
| `tablas/midterm_lambda.csv` | barrido de λ de la regla de percentiles (K = 10) |
| `tablas/midterm_protocolo.csv` | conteos del protocolo, AUC del LTR, parámetros elegidos (criterios A y B) |
| `tablas/ltr_importancia.csv` | importancia por permutación de los atributos del LTR |
| `tablas/activo_seleccion.csv` | barrido en validación (Recall, V, AporteMinoria, ΔVar) con las marcas de A y B |
| `tablas/activo_sensibilidad.csv` | sensibilidad de la elección a la tolerancia / exigencia |
| `tablas/recall_por_escritura.csv` | Recall/NDCG por escritura de la nota evaluada |
| `figuras/fig7_tradeoff.*` | regla de percentiles: afinidad vs. consenso |
| `figuras/fig8_pareto_activo.*`, `fig9_paneles_activo.*` | curvas de las tres reglas (★ criterio A, ◇ criterio B) |
| `data/midterm/eventos_test.npz` | rango de la nota evaluada por modelo y evento (+ escritura) |

## 7. Estructura

```
data/            (no versionado) raw/, subset/, split/, baselines/, midterm/
figuras/         figuras de los informes
tablas/          tablas de resultados (versionadas)
poster/          póster A1 (LaTeX, plantilla del curso); sus cifras y figuras salen de figuras_poster.py
*.py             scripts, en el orden de la sección 3 (activo.py es un módulo)
```
