# Proyecto RecSys — Recomendación de notas a evaluadores en Community Notes (X)

IIC3633 Sistemas Recomendadores, 2026-2 · Grupo 8: Sebastián Barría, Antonia Parra, Jeremías Tapia

- [Español](#español)
- [English](#english)

---

# Español

## Resumen

La mayoría de las notas de Community Notes nunca llega a una decisión y queda en *Needs More Ratings*, porque X exige acuerdo entre evaluadores que normalmente discrepan (*bridging*). Planteamos la pregunta "¿qué nota pendiente mostrarle a cada evaluador?" como un problema de recomendación activa multiobjetivo, que combina dos términos:

- **Afinidad:** la probabilidad de que el evaluador evalúe la nota (modelo LTR).
- **Valor para el consenso:** cuánto ayuda su voto a decidir la nota (riesgo de decisión × reducción de la incertidumbre del intercepto de la nota en el modelo de X).

Todo se evalúa offline, con un split temporal sobre los datos públicos de Community Notes (enero-junio de 2025).

## 1. Datos

Se usan los datos públicos de Community Notes:
<https://communitynotes.x.com/guide/en/under-the-hood/download-data>. En X están en `x.com/i/communitynotes/download-data`, con la sesión iniciada.

1. Descargar **todos** los zip de notas (*notes*), evaluaciones (*ratings*) e historial de estados (*note status history*).
2. Dejarlos **sin descomprimir** en `data/raw/`.

La carpeta `data/` no se sube al repositorio (está en `.gitignore`).

Se usan las notas creadas entre enero y junio de 2025 (UTC), con todas sus evaluaciones. Se dividen por mes de creación de la nota: train de enero a abril (340 240 notas) y test de mayo a junio (112 557 notas).

## 2. Instalación

Requiere Python 3 y estas bibliotecas:

```
pip install -U polars numpy scipy scikit-learn matplotlib
pip install sentence-transformers      # solo para embeddings.py
```

## 3. Orden de ejecución

Todos los scripts se ejecutan desde la raíz del repositorio, en este orden:


| # | Script | Qué hace | Salidas principales |
|---|---|---|---|
| 1 | `preparar_datos.py` | Filtra la ventana ene–jun 2025 desde los zip y la guarda en Parquet | `data/subset/` |
| 2 | `analisis_descriptivo.py` | Análisis descriptivo de los datos | `tablas/resumen.csv`, `figuras/fig1`–`fig5` |
| 3 | `split_data.py` | Split temporal por nota: train ene–abr, test may–jun | `data/split/{train,test}/` |
| 4 | `baselines.py` | Baselines: Random, Most Popular hasta t y Content-based TF-IDF | `tablas/baselines.csv` |
| 5 | `postura.py` | Modelo de X (factorización matricial con intercepto), entrenado solo con datos anteriores a test: postura f_u de cada evaluador, regularización y umbral "Útil" calibrado | `data/midterm/postura_*`, `tablas/postura_validacion*.csv`, `figuras/fig6_postura.*` |
| 6 | `embeddings.py` | Embeddings multilingües del texto de las notas (~1 h en CPU; guarda por partes y retoma si se interrumpe) | `data/midterm/embeddings.npy` |
| 6b | `unir_embeddings.py` | *(Solo si los embeddings se calcularon por partes en otro equipo)* Une las partes | `data/midterm/embeddings.npy` |
| 7 | `midterm.py` | Experimento principal: baselines, LTR, término de consenso, recomendador activo (usa `activo.py`) y desglose por escritura | ver sección 6 |
| 8 | `generar_tex_activo.py` | Genera macros y tablas LaTeX del informe a partir de `tablas/` y verifica las cifras citadas en el texto | `numeros_activo.tex`, `tabla_activo_*.tex` |
| — | `rehacer_figuras_activo.py` | *(Opcional)* Rehace fig8 y fig9 desde las tablas, sin volver a correr `midterm.py` | `figuras/fig8*`, `figuras/fig9*` |
| 9 | `figuras_poster.py` | Figuras, tabla y cifras del póster a partir de `tablas/`. Después se compila `poster/poster.tex` con pdfLaTeX | `poster/fig_*.pdf`, `poster/tabla_poster.tex`, `poster/numeros_poster.tex` |
| 10 | `generar_paper.py` | Tablas (LaTeX) y figura del paper a partir de `tablas/`: resultados K=10 con IC (dos bloques), K=5/20, Recall por escritura, barrido de validación con criterios A y B, importancia del LTR, y el entorno LaTeX que apila los paneles de la figura | `paper/tabla_*.tex`, `paper/fig_compromiso.pdf`, `paper/fig_compromiso.tex` |

`activo.py` no se ejecuta por sí solo: es el módulo del recomendador activo que importa `midterm.py`.

- **Prueba rápida:** `python midterm.py --max-events 20000 --max-val-events 10000`
- **Corrida completa** (la de los resultados importados): `python midterm.py`

Los pasos 8 y 9 solo leen `tablas/`, así que pueden ejecutarse sin los datos, con las tablas versionadas en el repositorio.

## 4. Protocolo de evaluación

Es el mismo en `baselines.py` y `midterm.py`:

- **Evento:** una evaluación (u, n, t) de una nota de test. La pregunta es: dado el evaluador u en el instante t, ¿qué nota pendiente le mostramos?
- **Relevante:** la nota n que el evaluador efectivamente evaluó. Cuenta **cualquier valoración** (útil, algo útil o no útil), porque cualquier voto ayuda a decidir la nota.
- **Candidatas en t:** notas creadas en las últimas 24 h, todavía sin decisión (Útil o No útil) en t y no evaluadas antes por u. La mediana es de 1 718 candidatas por evento.
- **Evaluadores:** los que tienen al menos 10 evaluaciones en train. Se toman hasta 3 eventos por evaluador y 100 000 eventos en total (88 755 evaluadores).
- **Eventos descartados porque la nota ya estaba decidida:** se reportan en `tablas/midterm_protocolo.csv`.
- **Datos para entrenar y elegir parámetros:** el LTR se entrena con eventos de abril, el último mes de train. Uno de cada diez de esos eventos se reserva (no se usa para entrenar) y con 3 000 de ellos se eligen los parámetros del recomendador activo. **El test (mayo–junio) no se usa para elegir nada.**

**Métricas** (K = 5, 10, 20; IC 95 % por bootstrap sobre evaluadores):

- **Recall@K** (tasa de acierto, porque hay un único ítem relevante) y **NDCG@K**.
- **Cobertura@K:** fracción de las notas candidatas distintas que aparecen en algún top-K.
- **AporteMinoria@K** (en el póster, *Minoría@K*): fracción del top-K en que el evaluador está del lado (según el signo de f_u) con menos evaluaciones previas en esa nota, Un empate cuenta 0,5. Random ≈ 0,5.
- **ReduccionVar@K (ΔVar):** reducción de la varianza del intercepto de la nota que produciría el voto del evaluador.
- **ValorDecision@K (V):** riesgo de decisión × reducción relativa de varianza (ver sección 5).
- La fila **observado** mide lo mismo sobre la nota que el evaluador realmente evaluó, es decor, el flujo actual de X.
- `tablas/recall_por_escritura.csv`: Recall y NDCG por escritura de la nota evaluada (latina, no latina, japonesa, árabe, …), para comparar TF-IDF, embeddings y LTR.

## 5. Modelos

**Notación.** En el código, el intercepto y el factor de la nota se llaman `b_n` y `g_n`; en el póster y el paper son `i_n` y `f_n`.

**Baselines**

- **Random**, **Most Popular** (evaluaciones de la nota antes de t) y **Content-based TF-IDF** (coseno entre la nota y el perfil del evaluador).
- **Content-emb:** igual que Content-based pero con embeddings multilingües (`paraphrase-multilingual-MiniLM-L12-v2`). Sirve para ver si corrigen la debilidad de TF-IDF en escrituras no latinas.
- **LTR:** HistGradientBoosting sobre 7 atributos de la nota y del evaluador: popularidad hasta t, popularidad en la última hora, edad de la nota, similitud TF-IDF y de embeddings con el historial del evaluador, coincidencia de escritura y tamaño del historial. No usa identificadores, así que puede puntuar notas nuevas.

**Término de consenso**

- **ΔVar:** reducción de la varianza del intercepto de la nota en el modelo de X si el evaluador vota. Se calcula en forma cerrada con Sherman–Morrison, inspirado en el aprendizaje activo de Rubens & Sugiyama (2007). Es mayor cuando el evaluador está del lado que le falta a la nota.
- **V (valor de decisión, `activo.py`):** `V(u,n) = riesgo(n) × ΔVar(u,n) / Var(b_n)`. El riesgo es la probabilidad, bajo la posterior de la nota, de que su estado final (Útil / No útil / sin decidir) difiera del que da la estimación actual. Así se anula el valor de las notas que ya están claramente decididas o que no pueden decidirse. El umbral "Útil" es el calibrado por `postura.py` (i_n ≥ 0,139), porque en nuestra reimplementación ninguna nota alcanza el 0,40 de X.

**Recomendador activo (`activo.py`).** Tres reglas para combinar afinidad y valor, cada una con un parámetro que va de "solo afinidad" (LTR) a "solo valor" (V):

- **EV (utilidad esperada):** `log q(n|u) + β · log(V + ε)`, con `q = softmax(T · logit p_LTR)` sobre las candidatas y ε = 1 % del V medio. β = 0 es el LTR; β = 1 es la utilidad esperada P(vota) × V.
- **Recorte:** se toman las M notas de mayor afinidad y se reordenan por V. M = K equivale al LTR y M = todas a V puro.
- **Percentiles (regla original):** `λ · pct(LTR) + (1 − λ) · pct(ΔVar)`.

**Elección del parámetro** (solo con los eventos de validación reservados, nunca con test). Se reportan dos criterios fijados de antemano:

- **Criterio A, afinidad primero** (`activo_ev`, `activo_recorte`, `activo_pct`): máximo V@10 sujeto a Recall@10 ≥ 0,9 × Recall@10 del LTR.
- **Criterio B, consenso primero** (`activo_ev_c`, `activo_recorte_c`, `activo_pct_c`): máximo Recall@10 sujeto a que el top-10 no empeore el consenso respecto de una asignación aleatoria: AporteMinoria@10 ≥ Random y V@10 ≥ Random. No se exige ΔVar, porque Random lo maximiza artificialmente al elegir notas casi sin votos.
- `tablas/activo_sensibilidad.csv` muestra qué se elegiría con otras tolerancias (0,8–0,95) y otras exigencias.

Opciones útiles de `midterm.py`: `--tol-afinidad`, `--metricas-consenso aporte valor`, `--betas`, `--recortes`, `--sin-embeddings`, `--sin-activo`, `--bootstrap`, `--max-events`.

## 6. Salidas de `midterm.py`

| Archivo | Contenido |
|---|---|
| `tablas/midterm_resultados.csv` | Todas las métricas (con IC) por modelo y K |
| `tablas/midterm_lambda.csv` | Barrido de λ de la regla de percentiles (K = 10) |
| `tablas/midterm_protocolo.csv` | Conteos del protocolo, AUC del LTR, T calibrada y parámetros elegidos (criterios A y B) |
| `tablas/ltr_importancia.csv` | Importancia por permutación de los atributos del LTR |
| `tablas/activo_seleccion.csv` | Barrido en validación (Recall, V, AporteMinoria, ΔVar) con las marcas de A y B |
| `tablas/activo_sensibilidad.csv` | Sensibilidad de la elección a la tolerancia y a la exigencia |
| `tablas/recall_por_escritura.csv` | Recall y NDCG por escritura de la nota evaluada |
| `figuras/fig7_tradeoff.*` | Regla de percentiles: afinidad vs. consenso |
| `figuras/fig8_pareto_activo.*`, `fig9_paneles_activo.*` | Curvas de las tres reglas (★ criterio A, ◇ criterio B) |
| `data/midterm/eventos_test.npz` | Rango de la nota evaluada por modelo y evento (y su escritura) |

## 7. Estructura

```
data/            (no versionado) raw/, subset/, split/, baselines/, midterm/
figuras/         figuras de los informes
tablas/          tablas de resultados (versionadas)
paper/          tablas y figura del paper (H3), generadas desde tablas/ con generar_paper.py
poster/          póster (LaTeX, plantilla del curso); sus cifras y figuras salen de figuras_poster.py
*.py             scripts, en el orden de la sección 3 (activo.py es un módulo)
run.log          registro de la corrida completa de midterm.py
```

---

# English

## Summary

Most Community Notes never reach a status and stay in *Needs More Ratings*, because X requires agreement between raters who usually disagree (*bridging*). We frame "which pending note should each rater be shown" as a multi-objective active recommendation problem that combines two terms:

- **Affinity:**  the probability that the rater rates the note (LTR model).
- **Value for consensus:** how much the rater's vote helps decide the note (decision risk × relative reduction of the uncertainty of the note's intercept in X's model). 

Everything is evaluated offline, with a temporal split on the public Community Notes data (January–June 2025).

> **Note on language.** The code, comments, file names and console output are in Spanish. All figures in `figuras/` (from `analisis_descriptivo.py`, `postura.py`, `midterm.py` and `rehacer_figuras_activo.py`) have **Spanish** titles, axis labels and legends. The poster files in `poster/` follow the language of `figuras_poster.py`. Table columns in `tablas/` also use Spanish names; the glossary below maps them to the terms used in this README.

**Glossary (Spanish → English):** *afinidad* → affinity · *valor de decisión / valor para el consenso* → decision value / value for consensus · *aporte minoría / Minoría* → minority share · *reducción de varianza* → variance reduction · *cobertura* → coverage · *recorte* → affinity cut · *percentiles* → percentile mix · *evaluador* → rater · *nota* → note · *postura* → stance · *escritura (latina / no latina)* → script (Latin / non-Latin) · *observado* → observed X flow · *Útil / No útil* → Helpful / Not Helpful.

## 1. Data
 
We use the public Community Notes data:
<https://communitynotes.x.com/guide/en/under-the-hood/download-data>. On X it is at `x.com/i/communitynotes/download-data` (you must be logged in).

1. Download **all** zip files for notes, ratings and note status history.
2. Place them, **without unzipping**, in `data/raw/`.

The `data/` folder is not committed to the repository (it is in `.gitignore`).

We use notes created between January and June 2025 (UTC), with all their ratings. They are split by the note's creation month: train from January to April (340,243 notes) and test from May to June (112,557 notes).

## 2. Installation

Requires Python 3 and these libraries:

```
pip install -U polars numpy scipy scikit-learn matplotlib
pip install sentence-transformers      # only for embeddings.py
```

## 3. Execution order

Run every script from the repository root, in this order:

| # | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `preparar_datos.py` | Filters the Jan–Jun 2025 window from the zip files and saves it as Parquet | `data/subset/` |
| 2 | `analisis_descriptivo.py` | Descriptive data analysis | `tablas/resumen.csv`, `figuras/fig1`–`fig5` |
| 3 | `split_data.py` | Temporal split by note: train Jan–Apr, test May–Jun | `data/split/{train,test}/` |
| 4 | `baselines.py` | Baselines: Random, Most Popular up to t, and Content-based TF-IDF | `tablas/baselines.csv` |
| 5 | `postura.py` | X's model (matrix factorization with intercepts), trained only on data before the test period: stance f_u for each rater, regularization and calibrated "Helpful" threshold | `data/midterm/postura_*`, `tablas/postura_validacion*.csv`, `figuras/fig6_postura.*` |
| 6 | `embeddings.py` | Multilingual embeddings of note text (~1 h on CPU; saves in parts and resumes if interrupted) | `data/midterm/embeddings.npy` |
| 6b | `unir_embeddings.py` | *(Only if the embeddings were computed in parts on another machine)* Merges the parts | `data/midterm/embeddings.npy` |
| 7 | `midterm.py` | Main experiment: baselines, LTR, consensus term, active recommender (uses `activo.py`) and breakdown by script | see section 6 |
| 8 | `generar_tex_activo.py` | Generates LaTeX macros and tables from `tablas/` and checks the figures quoted in the text | `numeros_activo.tex`, `tabla_activo_*.tex` |
| — | `rehacer_figuras_activo.py` | *(Optional)* Redraws fig8 and fig9 from the tables, without rerunning `midterm.py` | `figuras/fig8*`, `figuras/fig9*` |
| 9 | `figuras_poster.py` | Poster figures, table and numbers from `tablas/`. Then compile `poster/poster.tex` with pdfLaTeX | `poster/fig_*.pdf`, `poster/tabla_poster.tex`, `poster/numeros_poster.tex` |
| 10 | `generar_paper.py` | Paper (H3) tables and figure from `tablas/`: K=10 results with CIs (two blocks), K=5/20, Recall by script, validation sweep with criteria A and B, LTR importance, and the LaTeX environment that stacks the figure panels | `paper/tabla_*.tex`, `paper/fig_compromiso.pdf`, `paper/fig_compromiso.tex` |

`activo.py` is not run on its own: it is the active-recommender module imported by `midterm.py`.

- **Quick test:** `python midterm.py --max-events 20000 --max-val-events 10000`
- **Full run** (the one behind the reported results): `python midterm.py`

Steps 8 and 9 only read `tablas/`, so they can be run without the data, using the tables committed to the repository.

## 4. Evaluation protocol

It is the same in `baselines.py` and `midterm.py`:

- **Event:** a real rating (u, n, t) of a test note. The question is: given rater u at time t, which pending note should we show?
- **Relevant item:** the note n the rater actually rated. **Any rating** counts (helpful, somewhat helpful or not helpful), because any vote helps decide the note.
- **Candidates at t:** notes created in the last 24 h, still without a status (Helpful or Not Helpful) at t and not previously rated by u. The median is 1,718 candidates per event.
- **Raters:** those with at least 10 ratings in train. We take up to 3 events per rater and 100,000 events in total (88,755 raters).
- **Events dropped because the note was already decided:** reported in `tablas/midterm_protocolo.csv`.
- **Training and parameter selection data:** the LTR is trained on April events, the last month of train. One in ten of those events is held out (not used for training), and 3,000 of them are used to choose the active recommender's parameters. **The test set (May–June) is never used to choose anything.**

**Metrics** (K = 5, 10, 20; 95% bootstrap CIs over raters):

- **Recall@K** (hit rate, since there is a single relevant item) and **NDCG@K**.
- **Coverage@K** (`cobertura`): fraction of distinct candidate notes that appear in some top-K.
- **Minority share@K** (`aporte_minoria`; *Minoría@K* on the poster): fraction of the top-K in which the rater is on the side (by the sign of f_u) with fewer previous ratings on that note.
  A tie counts as 0.5. Random ≈ 0.5.
- **Variance reduction@K** (`reduccion_var`, ΔVar): reduction in the variance of the note's intercept that the rater's vote would produce.
- **Decision value@K** (`valor_decision`, V): decision risk × relative variance reduction (see section 5).
- The **observed** row (`observado`) measures the same on the note the rater actually rated, i.e. X's current flow.
- `tablas/recall_por_escritura.csv`: Recall and NDCG by the script of the rated note (Latin, non-Latin, Japanese, Arabic, …), to compare TF-IDF, embeddings and LTR.

## 5. Models

**Notation.** In the code, the note's intercept and factor are called `b_n` and `g_n`; on the poster and in the paper they are i_n and f_n.

**Baselines**

- **Random**, **Most Popular** (ratings of the note before t) and **Content-based TF-IDF** (cosine between the note and the rater's profile).
- **Content-emb:** like Content-based, but with multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`), to test whether they fix TF-IDF's weakness on non-Latin scripts.
- **LTR:** HistGradientBoosting on 7 note and rater features: popularity up to t, popularity in the last hour, note age, TF-IDF and embedding similarity to the rater's history, script match and history size. It uses no identifiers, so it can score brand-new notes.

**Consensus term**

- **ΔVar:** reduction in the variance of the note's intercept in X's model if the rater votes. Computed in closed form with Sherman–Morrison, inspired by the active learning of Rubens & Sugiyama (2007). It is larger when the rater is on the side the note is missing.
- **V (decision value, `activo.py`):** `V(u,n) = risk(n) × ΔVar(u,n) / Var(b_n)`. The risk is the probability, under the note's posterior, that its final status (Helpful / Not Helpful / undecided) differs from the one given by the current estimate. This removes the value of notes that are already clearly decided or cannot be decided. The "Helpful" threshold is the one calibrated by `postura.py` (i_n ≥ 0.139), because no note reaches X's 0.40 in our reimplementation.

**Active recommender (`activo.py`).** Three rules to combine affinity and value, each with one parameter that goes from "affinity only" (LTR) to "value only":

- **EV (expected utility):** `log q(n|u) + β · log(V + ε)`, with `q = softmax(T · logit p_LTR)` over the candidates and ε = 1% of the mean V. β = 0 is the LTR and β = 1 is the expected utility P(rates) × V.
- **Affinity cut** (`recorte`): take the M notes with the highest affinity and re-rank them by V. M = K is the LTR and M = all is pure V.
- **Percentile mix** (`pct`, original rule): `λ · pct(LTR) + (1 − λ) · pct(ΔVar)`.

**Parameter selection** (only on the held-out validation events, never on test). Two criteria fixed in advance are reported:

- **Criterion A, affinity first** (`activo_ev`, `activo_recorte`, `activo_pct`): maximize V@10 subject to Recall@10 ≥ 0.9 × the LTR's Recall@10.
- **Criterion B, consensus first** (`activo_ev_c`, `activo_recorte_c`, `activo_pct_c`): maximize Recall@10 subject to the top-10 not worsening consensus relative to random assignment: minority share@10 ≥ Random and V@10 ≥ Random. ΔVar is not required, because Random maximizes it artificially by picking notes with almost no votes.
- `tablas/activo_sensibilidad.csv` shows what would be chosen under other tolerances (0.8–0.95) and other requirements.

Useful `midterm.py` options: `--tol-afinidad`, `--metricas-consenso aporte valor`, `--betas`, `--recortes`, `--sin-embeddings`, `--sin-activo`, `--bootstrap`, `--max-events`.

## 6. Outputs of `midterm.py`

| File | Contents |
|---|---|
| `tablas/midterm_resultados.csv` | All metrics (with CIs) by model and K |
| `tablas/midterm_lambda.csv` | λ sweep of the percentile rule (K = 10) |
| `tablas/midterm_protocolo.csv` | Protocol counts, LTR AUC, calibrated T and chosen parameters (criteria A and B) |
| `tablas/ltr_importancia.csv` | Permutation importance of the LTR features |
| `tablas/activo_seleccion.csv` | Validation sweep (Recall, V, minority share, ΔVar) with A and B marked |
| `tablas/activo_sensibilidad.csv` | Sensitivity of the choice to the tolerance and requirements |
| `tablas/recall_por_escritura.csv` | Recall and NDCG by script of the rated note |
| `figuras/fig7_tradeoff.*` | Percentile rule: affinity vs. consensus (Spanish labels) |
| `figuras/fig8_pareto_activo.*`, `figuras/fig9_paneles_activo.*` | Curves of the three rules (★ criterion A, ◇ criterion B; Spanish labels) |
| `data/midterm/eventos_test.npz` | Rank of the rated note per model and event (and its script) |

## 7. Structure

```
data/            (not committed) raw/, subset/, split/, baselines/, midterm/
figuras/         report figures (Spanish labels)
tablas/          result tables (committed; Spanish column names)
poster/          poster (LaTeX, course template); its numbers and figures come from figuras_poster.py
paper/          paper (H3) tables and figure, generated from tablas/ by generar_paper.py
*.py             scripts, in the order of section 3 (activo.py is a module)
run.log          log of the full midterm.py run
```
