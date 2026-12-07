"""
Tablas y figura del PAPER (H3, en español) a partir de tablas/ — no vuelve a correr ningún modelo.

Uso (desde la raíz del repo, después de midterm.py):
    python generar_paper.py                  # escribe en paper/

Salidas (en paper/):
    tabla_resultados.tex   Tabla principal K=10 en dos bloques de una columna (Recall con IC 95 %, NDCG, Cobertura /
                           AporteMinoría, ΔVar, V), todos los modelos y reglas elegidas
    tabla_k.tex            Recall y NDCG para K = 5 y 20 (IC 95 % del Recall)
    tabla_escritura.tex    Recall@10 por escritura de la nota evaluada (RQ3)
    tabla_seleccion.tex    Barrido en validación con los puntos elegidos por los criterios A y B
    tabla_importancia.tex  Importancia por permutación de los atributos del LTR
    fig_compromiso.pdf     AporteMinoría@10 y V@10 frente a Recall@10 para las tres reglas (★ A, ◆ B)
    fig_compromiso.tex     Entorno figure del paper: recorta fig_compromiso.pdf (trim/clip) para apilar la leyenda y
                           los dos paneles en una columna
Los números se escriben con coma decimal (convención del paper). Las tablas y la figura usan [H] (paquete float),
igual que en el anexo del paper.
"""
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

BASE = Path(__file__).resolve().parent
TAB, OUT = BASE / "tablas", BASE / "paper"
OUT.mkdir(exist_ok=True)


def leer(nombre):
    with open(TAB / nombre, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v) if v not in ("", None) else math.nan
    except ValueError:
        return math.nan


def c(x, d=4):
    """Número con coma decimal; '--' si falta."""
    return "--" if x is None or math.isnan(x) else f"{x:.{d}f}".replace(".", "{,}")


RES = {(r["modelo"], int(r["K"])): {k: (num(v) if k != "modelo" else v) for k, v in r.items()}
       for r in leer("midterm_resultados.csv")}
PROTO = {}
for r in leer("midterm_protocolo.csv"):
    PROTO.setdefault(r["bloque"], {})[r["dato"]] = r["valor"]
ACT = PROTO["activo"]
bA, mA, lA = num(ACT["beta_elegido"]), num(ACT["recorte_elegido"]), num(ACT["lambda_elegido"])
bB, mB, lB = (num(ACT["beta_elegido_consenso"]), num(ACT["recorte_elegido_consenso"]),
              num(ACT["lambda_elegido_consenso"]))
g = lambda x: f"{x:g}".replace(".", "{,}")


def escribir(nombre, lineas):
    (OUT / nombre).write_text("% generado por generar_paper.py — no editar a mano\n" + "\n".join(lineas) + "\n",
                              encoding="utf-8")


# ------------------------------------------------------------------ Tabla principal (K = 10)
filas = [
    ("Random", "random"), ("Most Popular", "most_popular"), ("Content-Based (TF-IDF)", "content_based"),
    ("Content-Based (embeddings)", "content_emb"), (r"LTR entrenado", "ltr"), None,
    (r"Consenso puro ($\Delta$Var)", "consenso"), (r"Valor puro ($V$)", "valor"), None,
    (rf"EV, criterio A ($\beta={g(bA)}$)", "activo_ev"), (rf"Recorte, criterio A ($M={g(mA)}$)", "activo_recorte"),
    (rf"Percentiles, criterio A ($\lambda={g(lA)}$)", "activo_pct"), None,
    (rf"EV, criterio B ($\beta={g(bB)}$)", "activo_ev_c"), (rf"Recorte, criterio B ($M={g(mB)}$)", "activo_recorte_c"),
    (rf"Percentiles, criterio B ($\lambda={g(lB)}$)", "activo_pct_c"), None,
    ("Flujo observado (X)", "observado"),
]
L = [r"\begin{table}[H]", r"\centering\scriptsize",
     r"\caption{Resultados en el conjunto de prueba ($K=10$; 100.000 eventos), separados en dos bloques con las mismas "
     r"filas. Recall con intervalo de confianza al 95\,\% por bootstrap sobre evaluadores (los IC de las demás métricas "
     r"están en el repositorio). $\Delta$Var y $V$ en unidades de $10^{-3}$. Los parámetros de las reglas se eligieron "
     r"solo con validación (Sección~\ref{sec:parametros}).}",
     r"\label{tab:resultados}", r"\setlength{\tabcolsep}{3pt}"]
bloques = [("Recall@10 [IC 95\\,\\%] & NDCG@10 & Cobertura",
            lambda r: ("--" if math.isnan(r["recall"]) else
                       f"{c(r['recall'])} [{c(r['recall_lo'])}; {c(r['recall_hi'])}]") +
            f" & {c(r['ndcg'])} & {c(r['cobertura'])}"),
           ("AporteMinoría & $\\Delta$Var & $V$",
            lambda r: f"{c(r['aporte_minoria'])} & {c(r['reduccion_var'] * 1e3, 3)} & {c(r['valor_decision'] * 1e3, 2)}")]
for i, (cab, celdas) in enumerate(bloques):
    # el primer bloque omite el flujo observado (no es un ranking: no tiene Recall)
    filas_b = filas[:-2] if i == 0 else filas
    if i:
        L += ["", r"\vspace{6pt}"]
    L += [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", f"Modelo & {cab} \\\\", r"\midrule"]
    for f in filas_b:
        if f is None:
            L.append(r"\midrule")
            continue
        nom, m = f
        L.append(f"{nom} & {celdas(RES[(m, 10)])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
L.append(r"\end{table}")
escribir("tabla_resultados.tex", L)

# ------------------------------------------------------------------ K = 5 y 20
filas_k = [("Random", "random"), ("Most Popular", "most_popular"), ("CB TF-IDF", "content_based"),
           ("CB embeddings", "content_emb"), ("LTR", "ltr"), (rf"EV-A ($\beta={g(bA)}$)", "activo_ev"),
           (rf"EV-B ($\beta={g(bB)}$)", "activo_ev_c")]
L = [r"\begin{table}[H]", r"\centering\scriptsize",
     r"\caption{Recall y NDCG para $K=5$ y $K=20$ (IC 95\,\% del Recall por bootstrap).}", r"\label{tab:k}",
     r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
     r"Modelo & Recall@5 & NDCG@5 & Recall@20 & NDCG@20 \\", r"\midrule"]
semi = max((RES[(m, k)]["recall_hi"] - RES[(m, k)]["recall_lo"]) / 2 for _, m in filas_k for k in (5, 20))
L[2] = (r"\caption{Recall y NDCG para $K=5$ y $K=20$. El semiancho del IC 95\,\% del Recall (bootstrap sobre "
        rf"evaluadores) es a lo más {c(semi, 3)}.}}")
for nom, m in filas_k:
    r5, r20 = RES[(m, 5)], RES[(m, 20)]
    L.append(f"{nom} & {c(r5['recall'])} & {c(r5['ndcg'])} & {c(r20['recall'])} & {c(r20['ndcg'])} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
escribir("tabla_k.tex", L)

# ------------------------------------------------------------------ por escritura (RQ3)
ESC = {(r["grupo"], r["modelo"], int(r["K"])): r for r in leer("recall_por_escritura.csv")}
grupos = [("todas", "Todas"), ("latina", "Latina"), ("no_latina", "No latina"), ("japonesa", "\\quad Japonesa"),
          ("hebrea", "\\quad Hebrea")]
L = [r"\begin{table}[H]", r"\centering\footnotesize",
     r"\caption{Recall@10 según la escritura de la nota evaluada, con IC 95\,\% por bootstrap. $n$: eventos de prueba.}",
     r"\label{tab:escritura}", r"\setlength{\tabcolsep}{3pt}",
     r"\begin{tabular}{@{}lrccc@{}}", r"\toprule",
     r"Escritura & $n$ & CB TF-IDF & CB embeddings & LTR \\", r"\midrule"]
for gk, gn in grupos:
    if (gk, "ltr", 10) not in ESC:
        continue
    n = int(ESC[(gk, "ltr", 10)]["eventos"])
    celdas = []
    for m in ("content_based", "content_emb", "ltr"):
        r = ESC[(gk, m, 10)]
        celdas.append(f"{c(num(r['recall']), 3)}\\,$\\pm${c((num(r['recall_hi']) - num(r['recall_lo'])) / 2, 3)}")
    L.append(f"{gn} & {n:,}".replace(",", ".") + " & " + " & ".join(celdas) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
escribir("tabla_escritura.tex", L)

# ------------------------------------------------------------------ selección en validación
SEL = leer("activo_seleccion.csv")
nombre_fam = {"random": "Random", "ltr": "LTR", "ev": "EV", "recorte": "Recorte", "pct": "Percentiles"}
sim = {"ev": r"\beta", "recorte": "M", "pct": r"\lambda"}
L = [r"\begin{table}[H]", r"\centering\scriptsize",
     r"\caption{Barrido de parámetros en los " + f"{int(num(ACT['eventos_seleccion'])):,}".replace(",", ".") +
     r" eventos de validación ($K=10$, $V$ en $10^{-3}$). A: máximo $V$ con Recall $\geq 0{,}9\times$ LTR. "
     r"B: máximo Recall con AporteMinoría y $V$ $\geq$ Random. $\star$: elegido. Barrido completo en "
     r"\texttt{tablas/activo\_seleccion.csv}.}",
     r"\label{tab:seleccion}", r"\setlength{\tabcolsep}{3.5pt}",
     r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
     r"Regla & Parám. & Recall & AporteMin. & $V$ & A & B \\", r"\midrule"]
MOSTRAR = {"ev": {0.1, 0.15, 0.2, 0.25, 0.3, 0.4}, "recorte": {12, 15, 20, 30, 40, 50}, "pct": {0.9, 0.95, 0.98, 0.99}}
fam_prev = None
for r in SEL:
    fam = r["familia"]
    if fam in MOSTRAR and round(num(r["param"]), 4) not in MOSTRAR[fam]:
        continue
    if fam_prev is not None and fam != fam_prev and fam not in ("ltr",):
        L.append(r"\midrule")
    fam_prev = fam
    par = "--" if fam in ("random", "ltr") else f"${sim[fam]}={g(num(r['param']))}$"

    def marca(cumple, elegido):
        if r.get(elegido) == "1":
            return r"$\star$"
        return "sí" if r.get(cumple) == "1" else ("--" if r.get(cumple) in ("", None) else "no")
    L.append(f"{nombre_fam[fam]} & {par} & {c(num(r['recall']))} & {c(num(r['aporte']), 3)} & "
             f"{c(num(r['valor']) * 1e3, 2)} & {marca('cumple_tol', 'elegido')} & "
             f"{marca('cumple_consenso', 'elegido_consenso')} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
escribir("tabla_seleccion.tex", L)

# ------------------------------------------------------------------ importancia
desc = {"log_pop_1h": "Evaluaciones en la última hora", "sim_tfidf": "Similitud TF-IDF con historial",
        "escritura": "Coincidencia de escritura", "log_pop": "Evaluaciones hasta $t$",
        "edad_h": "Antigüedad de la nota (h)", "sim_emb": "Similitud de embeddings",
        "log_hist": "Tamaño del historial"}
L = [r"\begin{table}[H]", r"\centering\scriptsize",
     r"\caption{Importancia por permutación de los atributos del LTR (caída del AUC de validación, AUC $= "
     + c(num(PROTO["ltr"]["auc_validacion"])) + r"$).}", r"\label{tab:importancia}",
     r"\begin{tabular}{@{}llc@{}}", r"\toprule", r"Atributo & Descripción & $\Delta$AUC \\", r"\midrule"]
for r in leer("ltr_importancia.csv"):
    L.append(f"\\texttt{{{r['feature'].replace('_', chr(92) + '_')}}} & {desc.get(r['feature'], '')} & "
             f"{c(num(r['importancia_auc']))}\\,$\\pm${c(num(r['desv']))} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
escribir("tabla_importancia.tex", L)

# ------------------------------------------------------------------ figura del compromiso
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["FreeSans", "Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 7.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e4e4",
    "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.6,
})
C_EV, C_REC, C_PCT, GRIS, TINTA = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"
K = 10
R10 = {m: RES[(m, K)] for (m, k) in RES if k == K}


def curva(pref, conv, ini, fin):
    ms = sorted([m for m in R10 if m.startswith(pref)], key=lambda m: conv(m[len(pref):]))
    return ini + ms + fin


fams = [("Utilidad esperada (EV, $\\beta$)", C_EV, "o", curva("ev_b", float, ["ltr"], ["valor"]), "activo_ev", "activo_ev_c"),
        ("Recorte ($M$)", C_REC, "^", curva("recorte_M", int, ["ltr"], ["valor"]), "activo_recorte", "activo_recorte_c"),
        ("Percentiles ($\\lambda$)", C_PCT, "s",
         ["ltr"] + sorted([m for m in R10 if m.startswith("propuesto_l")], key=lambda m: -float(m[11:])) + ["consenso"],
         "activo_pct", "activo_pct_c")]
fig, axes = plt.subplots(1, 2, figsize=(17.8 / 2.54, 5.6 / 2.54))
for ax, met, ylab, logy in [(axes[0], "aporte_minoria", "AporteMinoría@10", False),
                            (axes[1], "valor_decision", "$V$@10 (escala log)", True)]:
    for nom, col, mk, ms, mA_, mB_ in fams:
        ms = [m for m in ms if not math.isnan(R10[m]["recall"])]
        ax.plot([R10[m]["recall"] for m in ms], [R10[m][met] for m in ms], "-", color=col, lw=1.1, marker=mk, ms=2.8,
                mec="white", mew=0.4, label=nom, zorder=3)
        for m, mk2, sz in [(mA_, "*", 8), (mB_, "D", 4.5)]:
            ax.plot(R10[m]["recall"], R10[m][met], mk2, ms=sz, color=col, mec=TINTA, mew=0.7, zorder=6)
    ax.axhline(R10["random"][met], color=GRIS, ls=":", lw=0.9)
    ax.axhline(R10["observado"][met], color="#555555", ls="--", lw=0.9)
    etiquetas = ([("random", "Random", 3, 6, "left"), ("content_emb", "CB emb.", 0, -13, "center"),
                  ("content_based", "CB TF-IDF", 0, -7, "center"), ("most_popular", "Most Popular", 5, 0, "left"),
                  ("ltr", "LTR", 4, -6, "left")] if not logy else
                 [("random", "Random", 0, -9, "center"), ("content_emb", "CB emb.", 0, -16, "center"),
                  ("content_based", "CB TF-IDF", 14, -9, "left"), ("most_popular", "Most Popular", 5, 0, "left"),
                  ("ltr", "LTR", 4, -6, "left")])
    for m, lab, dx, dy, ha in etiquetas:
        ax.plot(R10[m]["recall"], R10[m][met], "s", color="#6e6e6e", ms=3.2, zorder=4)
        ax.annotate(lab, (R10[m]["recall"], R10[m][met]), xytext=(dx, dy), textcoords="offset points", fontsize=6.3,
                    color="#555555", va="center", ha=ha, zorder=7,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.8))
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("Recall@10 (afinidad)")
    ax.set_ylabel(ylab)
    ax.set_xlim(-0.01, 0.34)
h_, l_ = axes[0].get_legend_handles_labels()
h_ += [Line2D([], [], color=GRIS, ls=":", lw=0.9), Line2D([], [], color="#555555", ls="--", lw=0.9),
       Line2D([], [], ls="", marker="*", ms=7, color="white", mec=TINTA), Line2D([], [], ls="", marker="D", ms=4, color="white", mec=TINTA)]
l_ += ["Random", "Flujo observado", "Criterio A", "Criterio B"]
fig.legend(h_, l_, loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.02), handlelength=1.6, columnspacing=1.0)
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=2)
fig.savefig(OUT / "fig_compromiso.pdf")
fig.savefig(OUT / "fig_compromiso.png", dpi=200)

# Entorno de la figura en el anexo: recorta la figura anterior (vectorial) en leyenda izquierda/derecha y panel
# izquierdo/derecho, y los apila en una columna. Recortes en bp sobre la página de 17,8 x 5,6 cm.
ancho_bp = 17.8 / 2.54 * 72
izq, der = 253.80, ancho_bp - 253.80          # mitad izquierda / derecha
recortes = [(f"0.00bp 144.34bp {der:.2f}bp 0.00bp", "[-1pt]"),     # leyenda, mitad izquierda
            (f"{izq:.2f}bp 144.34bp -0.15bp 0.00bp", "[2pt]"),     # leyenda, mitad derecha
            (f"0.00bp 5.74bp {der:.2f}bp 18.00bp", "[4pt]"),       # panel AporteMinoría
            (f"{izq:.2f}bp 5.74bp -0.15bp 18.00bp", "")]           # panel V
L = [r"\begin{figure}[H]", r"  \centering",
     "  % Figura original recortada (vectorial): leyenda en dos filas + dos paneles apilados."]
for i, (trim, sep) in enumerate(recortes):
    fin = "" if i == len(recortes) - 1 else "\\\\" + sep
    L.append(f"  \\includegraphics[width=\\linewidth,trim={trim},clip]{{figuras/fig_compromiso.pdf}}{fin}")
L += [r"  \Description{Curvas de compromiso entre Recall@10 y AporteMinoría (panel superior) o valor de consenso V "
      r"(panel inferior) para tres reglas de recomendación, con parámetros seleccionados y baselines destacados.}",
      r"  \caption{Compromiso entre afinidad (Recall@10) y consenso en prueba para las tres reglas, desde solo afinidad "
      r"($LTR$, derecha) hasta solo consenso (izquierda: $V$ puro, o $\Delta$Var puro en percentiles). Panel superior: "
      r"AporteMinoría@10; panel inferior: $V$@10 en escala logarítmica. Estrellas: parámetros del criterio A; rombos: "
      r"criterio B, ambos elegidos solo con validación. Cuadrados grises: baselines.}",
      r"  \label{fig:compromiso}", r"\end{figure}"]
escribir("fig_compromiso.tex", L)
print("listo:", ", ".join(sorted(p.name for p in OUT.iterdir())))
