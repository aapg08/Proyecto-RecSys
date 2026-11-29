"""
Figuras, tabla y cifras del PÓSTER (en inglés) a partir de tablas/ — no vuelve a correr nada.

Uso (desde la raíz del repo, después de midterm.py):
    python figuras_poster.py                 # escribe en poster/
    python figuras_poster.py --salida otra/carpeta

Salidas (todas en la carpeta de salida):
    fig_tradeoff.pdf     afinidad vs. consenso (AporteMinoría@10 y V@10 vs. Recall@10) de las tres reglas
    fig_afinidad.pdf     Recall@10 (IC 95 %) de los modelos de afinidad, por escritura de la nota evaluada
    tabla_poster.tex     tabla principal K=10
    numeros_poster.tex   macros con las cifras que cita el texto del póster
Funciona con las tablas de H2 (sin Content-emb, criterio B ni desglose por escritura) y con las de H3.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--tablas", default=str(BASE / "tablas"))
ap.add_argument("--salida", default=str(BASE / "poster"))
ap.add_argument("--K", type=int, default=10)
args = ap.parse_args()
TAB, OUT, K = Path(args.tablas), Path(args.salida), args.K
OUT.mkdir(parents=True, exist_ok=True)

CM = 1 / 2.54
TINTA, TINTA2, GRIS, GRILLA = "#191919", "#555555", "#8a8a8a", "#e4e4e4"
C_EV, C_REC, C_PCT = "#257de0", "#f47230", "#00b894"          # categóricos 1-3 (validados, todos los pares)
C_LAT, C_NOLAT = "#6a4ce2", "#f2a600"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["FreeSans", "Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "FreeSans", "mathtext.it": "FreeSans:italic",
    "font.size": 19, "axes.labelsize": 21, "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 18,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRIS, "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": GRILLA, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def leer(nombre):
    p = TAB / nombre
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v) if v not in ("", None) else math.nan
    except ValueError:
        return math.nan


R = {r["modelo"]: {k: (num(v) if k != "modelo" else v) for k, v in r.items()}
     for r in leer("midterm_resultados.csv") if int(r["K"]) == K}
PROTO = {}
for r in leer("midterm_protocolo.csv"):
    PROTO.setdefault(r["bloque"], {})[r["dato"]] = r["valor"]
ACT = PROTO.get("activo", {})
ESC = leer("recall_por_escritura.csv")
TIENE_B = "activo_ev_c" in R
TIENE_EMB = "content_emb" in R


def p_(clave, bloque="activo"):
    return num(PROTO.get(bloque, {}).get(clave))


def fmt_par(x):
    return f"{x:g}"


# ---------------------------------------------------------------- figura 1: compromiso afinidad vs. consenso
def curva(pref, conv, extremos):
    ms = sorted([m for m in R if m.startswith(pref)], key=lambda m: conv(m[len(pref):]))
    return [m for m in extremos[0]] + ms + [m for m in extremos[1]]


familias = [
    ("Expected utility (EV, β)", C_EV, "o", curva("ev_b", float, (["ltr"], ["valor"]))),
    ("Affinity cut (M)", C_REC, "^", curva("recorte_M", int, (["ltr"], ["valor"]))),
    ("Percentile mix (λ)", C_PCT, "s", ["ltr"] + sorted([m for m in R if m.startswith("propuesto_l")],
                                                         key=lambda m: -float(m[11:])) + ["consenso"]),
]
base = [("random", "Random"), ("most_popular", "Most Popular"), ("content_based", "Content TF-IDF"), ("ltr", "LTR")]
off_base = {"random": (8, 16, "left"), "most_popular": (10, 2, "left"), "content_based": (0, -22, "center"),
            "ltr": (10, -8, "left")}
off_v = ("random", "content_based")     # panel V: evita las curvas

fig, axes = plt.subplots(1, 2, figsize=(40 * CM, 13.8 * CM))
for ax, met, ylab, logy in [(axes[0], "aporte_minoria", f"Votes on the minority side@{K}", False),
                            (axes[1], "valor_decision", f"Decision value V@{K}  (log)", True)]:
    for nom, c, mk, ms in familias:
        ms = [m for m in ms if m in R and not math.isnan(R[m].get("recall", math.nan))]
        ax.plot([R[m]["recall"] for m in ms], [R[m][met] for m in ms], "-", color=c, lw=2.4, zorder=3,
                marker=mk, ms=7.5, mec="white", mew=1.2, label=nom)
    ax.axhline(R["random"][met], color=GRIS, ls=":", lw=1.8, zorder=2)
    ax.axhline(R["observado"][met], color=TINTA2, ls="--", lw=1.8, zorder=2)
    for m, lab in base:
        if m in R:
            ax.plot(R[m]["recall"], R[m][met], "s", color="#6e6e6e", ms=9, zorder=4, mec="white", mew=1.2)
            if logy and m in off_v:        # panel V: etiqueta bajo la línea de Random, con guía al punto
                ax.annotate(lab, (R[m]["recall"], R[m][met]), xytext=(R[m]["recall"] + (0.004 if m == "random" else 0.03), R[m][met] * (0.5 if m == "random" else 0.4)),
                            textcoords="data", fontsize=18, color=TINTA2, ha="left", va="center", zorder=5,
                            arrowprops=dict(arrowstyle="-", color=GRIS, lw=1.0, shrinkA=2, shrinkB=4),
                            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
                continue
            dx, dy, ha = off_base[m]
            ax.annotate(lab, (R[m]["recall"], R[m][met]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=18, color=TINTA2, ha=ha, va="center", zorder=5,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    for m, mk, lab, ms_, fc in [("activo_ev", "*", "A", 24, TINTA), ("activo_ev_c", "D", "B", 13, "white")]:
        if m in R:
            ax.plot(R[m]["recall"], R[m][met], mk, color=TINTA, mfc=fc, mew=2.2, ms=ms_, zorder=6)
            ax.annotate(lab, (R[m]["recall"], R[m][met]), xytext=(-18, 20), textcoords="offset points",
                        fontsize=20, color=TINTA, ha="center", va="center")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(f"Recall@{K}  (affinity)")
    ax.set_ylabel(ylab)
    ax.set_xlim(-0.01, max(R["ltr"]["recall"], R.get("content_emb", R["ltr"])["recall"]) * 1.2)
from matplotlib.lines import Line2D  # noqa: E402
h_, l_ = axes[0].get_legend_handles_labels()
h_ += [Line2D([], [], color=GRIS, ls=":", lw=1.8), Line2D([], [], color=TINTA2, ls="--", lw=1.8),
       Line2D([], [], ls="", marker="*", color=TINTA, ms=16)]
l_ += ["Random assignment", "Observed X flow (what raters chose)", "A: affinity-first (tuned on validation)"]
if TIENE_B:
    h_.append(Line2D([], [], ls="", marker="D", color=TINTA, mfc="white", mew=2, ms=10))
    l_.append("B: consensus-first (tuned on validation)")
fig.legend(h_, l_, loc="upper center", ncol=4, handlelength=1.8, fontsize=16.5,
           columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(w_pad=3, rect=(0, 0, 1, 0.85))
fig.savefig(OUT / "fig_tradeoff.pdf")
fig.savefig(OUT / "fig_tradeoff.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- figura 2: afinidad por escritura
mods = [("random", "Random"), ("most_popular", "Most Popular"), ("content_based", "Content TF-IDF"),
        ("content_emb", "Content embeddings"), ("ltr", "LTR (ours)")]
mods = [(m, n) for m, n in mods if m in R]
fig, ax = plt.subplots(figsize=(19 * CM, 9.8 * CM))
if ESC:
    E = {(r["grupo"], r["modelo"]): r for r in ESC if int(r["K"]) == K}
    grupos = [("latina", "Latin script", C_LAT), ("no_latina", "Non-Latin script", C_NOLAT)]
    h = 0.38
    for j, (g, gl, c) in enumerate(grupos):
        ys = [i + (j - 0.5) * h for i in range(len(mods))]
        vals = [num(E[(g, m)]["recall"]) if (g, m) in E else math.nan for m, _ in mods]
        lo = [v - num(E[(g, m)]["recall_lo"]) if (g, m) in E else 0 for (m, _), v in zip(mods, vals)]
        hi = [num(E[(g, m)]["recall_hi"]) - v if (g, m) in E else 0 for (m, _), v in zip(mods, vals)]
        n_ev = next((int(E[(g, m)]["eventos"]) for m, _ in mods if (g, m) in E), 0)
        ax.barh(ys, vals, height=h * 0.92, color=c, label=f"{gl} (n = {n_ev:,})", zorder=3)
        ax.errorbar(vals, ys, xerr=[lo, hi], fmt="none", ecolor=TINTA, elinewidth=1.4, capsize=3, zorder=4)
        for y, v, e in zip(ys, vals, hi):
            if not math.isnan(v):
                ax.text(v + e + 0.004, y, f"{v:.3f}", va="center", fontsize=15, color=TINTA2)
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=17, handlelength=1.2,
               columnspacing=1.0, handletextpad=0.4)
else:
    vals = [R[m]["recall"] for m, _ in mods]
    lo = [R[m]["recall"] - R[m]["recall_lo"] for m, _ in mods]
    hi = [R[m]["recall_hi"] - R[m]["recall"] for m, _ in mods]
    ax.barh(range(len(mods)), vals, height=0.6, color=C_LAT, zorder=3)
    ax.errorbar(vals, range(len(mods)), xerr=[lo, hi], fmt="none", ecolor=TINTA, elinewidth=1.4, capsize=3, zorder=4)
    for i, (v, e) in enumerate(zip(vals, hi)):
        ax.text(v + e + 0.004, i, f"{v:.3f}", va="center", fontsize=15, color=TINTA2)
ax.set_yticks(range(len(mods)))
ax.set_yticklabels([n for _, n in mods], fontsize=19)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set_xlabel(f"Recall@{K}  (95% CI over raters)")
x_max = max(R[m]["recall_hi"] for m, _ in mods)
if ESC:
    x_max = max([x_max] + [num(r["recall_hi"]) for r in ESC if int(r["K"]) == K
                           and r["grupo"] in ("latina", "no_latina") and r["modelo"] in dict(mods)])
ax.set_xlim(0, x_max * 1.2)
fig.tight_layout(rect=(0, 0, 1, 0.9 if ESC else 1))
fig.savefig(OUT / "fig_afinidad.pdf")
fig.savefig(OUT / "fig_afinidad.png", dpi=150)
plt.close(fig)


# ---------------------------------------------------------------- tabla principal
def ci(m, c):
    return f"{R[m][c]:.3f}" if c in R[m] and not math.isnan(R[m][c]) else "--"


filas = [("Random", "random"), ("Most Popular", "most_popular"), ("Content TF-IDF", "content_based")]
if TIENE_EMB:
    filas.append(("Content embeddings", "content_emb"))
filas += [("LTR (affinity)", "ltr"), ("---", None),
          (rf"EV-A ($\beta^*\!=\!{fmt_par(p_('beta_elegido'))}$)", "activo_ev")]
if TIENE_B:
    filas.append((rf"EV-B ($\beta^*\!=\!{fmt_par(p_('beta_elegido_consenso'))}$)", "activo_ev_c"))
filas += [("---", None), ("Observed flow", "observado")]
mejor = {c: max(R[m][c] for _, m in filas if m and m != "observado" and not math.isnan(R[m].get(c, math.nan)))
         for c in ("recall", "ndcg", "aporte_minoria", "valor_decision")}
L = [r"\begin{tabular}{@{}l c c c c@{}}", r"\toprule",
     rf"@{K} & \textbf{{Recall}} & \textbf{{NDCG}} & \textbf{{Minority}} & \textbf{{V}} {{\footnotesize($10^{{-3}}$)}} \\",
     r"\midrule"]
for nom, m in filas:
    if m is None:
        L.append(r"\midrule")
        continue
    f = R[m]

    def cel(c, d=3, esc=1.0):
        v = f.get(c, math.nan)
        if math.isnan(v):
            return "--"
        s = f"{v * esc:.{d}f}"
        return rf"\textbf{{{s}}}" if m != "observado" and abs(v - mejor[c]) < 1e-12 else s
    L.append(rf"{nom} & {cel('recall')} & {cel('ndcg')} & {cel('aporte_minoria')} & {cel('valor_decision', 2, 1e3)} \\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "tabla_poster.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- cifras del texto
def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


TEST, VAL = PROTO.get("test", {}), next((v for k, v in PROTO.items() if k.startswith("val")), {})
M = {
    "nEventos": f"{int(num(TEST.get('eventos'))):,}", "nEvaluadores": f"{int(num(TEST.get('evaluadores'))):,}",
    "nCandMed": f"{num(PROTO['test_resumen']['candidatas_mediana']):,.0f}",
    "pctPerdidos": pct(num(TEST.get("pct_perdidos_por_nota_decidida"))),
    "aucLTR": f"{num(PROTO['ltr']['auc_validacion']):.3f}", "nSel": f"{int(p_('eventos_seleccion')):,}",
    "recLTR": f"{R['ltr']['recall']:.3f}", "recRandom": f"{R['random']['recall']:.4f}",
    "recMP": f"{R['most_popular']['recall']:.3f}", "recCB": f"{R['content_based']['recall']:.3f}",
    "xLTRmp": f"{R['ltr']['recall'] / R['most_popular']['recall']:.1f}",
    "minObs": f"{R['observado']['aporte_minoria']:.3f}", "minRandom": f"{R['random']['aporte_minoria']:.3f}",
    "minLTR": f"{R['ltr']['aporte_minoria']:.3f}",
    "minObsPct": pct(R["observado"]["aporte_minoria"]), "minRandomPct": pct(R["random"]["aporte_minoria"], 0),
    "betaA": fmt_par(p_("beta_elegido")), "recA": f"{R['activo_ev']['recall']:.3f}",
    "minA": f"{R['activo_ev']['aporte_minoria']:.3f}",
    "VA": f"{R['activo_ev']['valor_decision'] * 1e3:.2f}", "VLTR": f"{R['ltr']['valor_decision'] * 1e3:.2f}",
    "VRandom": f"{R['random']['valor_decision'] * 1e3:.2f}", "VObs": f"{R['observado']['valor_decision'] * 1e3:.2f}",
    "xVA": f"{R['activo_ev']['valor_decision'] / R['ltr']['valor_decision']:.1f}",
    "pctRecA": f"{100 * R['activo_ev']['recall'] / R['ltr']['recall']:.0f}\\%",
}
if TIENE_B:
    M.update({"betaB": fmt_par(p_("beta_elegido_consenso")), "recB": f"{R['activo_ev_c']['recall']:.3f}",
              "minB": f"{R['activo_ev_c']['aporte_minoria']:.3f}",
              "VB": f"{R['activo_ev_c']['valor_decision'] * 1e3:.2f}",
              "pctRecB": f"{100 * R['activo_ev_c']['recall'] / R['ltr']['recall']:.0f}\\%",
              "xVB": f"{R['activo_ev_c']['valor_decision'] / R['ltr']['valor_decision']:.1f}",
              "xBrand": f"{R['activo_ev_c']['recall'] / R['random']['recall']:.0f}",
              "xEVcutB": f"{R['activo_ev_c']['recall'] / R['activo_recorte_c']['recall']:.1f}",
              "xEVpctB": f"{R['activo_ev_c']['recall'] / R['activo_pct_c']['recall']:.1f}"})
if TIENE_EMB:
    M["recEmb"] = f"{R['content_emb']['recall']:.3f}"
if ESC:
    E = {(r["grupo"], r["modelo"]): r for r in ESC if int(r["K"]) == K}
    for g, tag in [("latina", "Lat"), ("no_latina", "NoLat")]:
        for m, t2 in [("content_based", "CB"), ("content_emb", "Emb"), ("ltr", "LTR")]:
            if (g, m) in E:
                M[f"rec{t2}{tag}"] = f"{num(E[(g, m)]['recall']):.3f}"
        if (g, "ltr") in E:
            M[f"nEv{tag}"] = f"{int(E[(g, 'ltr')]['eventos']):,}"
txt = "% generado por figuras_poster.py — no editar a mano\n" + "".join(
    rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in M.items())
txt += rf"\newcommand{{\tieneB}}{{{1 if TIENE_B else 0}}}" + "\n"
(OUT / "numeros_poster.tex").write_text(txt, encoding="utf-8")
print("listo:", ", ".join(p.name for p in sorted(OUT.iterdir()) if p.suffix in (".pdf", ".tex")))
