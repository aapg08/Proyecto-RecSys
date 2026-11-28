"""
Diseño del recomendador activo multiobjetivo (H2). Solo numpy/scipy (+ matplotlib para la figura).

Lo usa midterm.py (ver parche). Se puede probar suelto:  python -c "import activo"

PROBLEMA QUE RESUELVE (diagnóstico sobre la primera versión de midterm.py)
  1. Mezclar por PERCENTILES tira la afinidad a la basura: entre las 10 mejores notas de ~1700 candidatas
     el percentil del LTR varía ~0.6 %, mientras que el del término de consenso varía en [0,1]. Con λ=0.9
     el consenso ya manda: por eso el Recall cae de 0.30 a 0.07 y la curva λ no es un compromiso real.
  2. El término ΔVar mide solo cuánta varianza del intercepto se reduce, no si ESO IMPORTA para la decisión:
     premia notas sin votos aunque nunca se acerquen al umbral. Solo ranking por ΔVar da Recall < Random.
  3. No hay regla para elegir λ: se miró en test.

DISEÑO
  Estado de la nota en t  : posterior ridge (b_n, g_n) con los parámetros de los evaluadores congelados
                            (postura.py).  r_v = y_v - mu - b_v = b_n + g_n f_v + eps,  eps ~ N(0, sigma2).
  Valor de pedirle el voto: V(u,n) = RIESGO(n) x G(u,n)
        G(u,n)  = reducción RELATIVA de Var(b_n) si vota u = [(M⁻¹x)_0² / (1 + xᵀM⁻¹x)] / (M⁻¹)_00,  x=(1,f_u)
                  (es el ΔVar de midterm.py dividido por Var(b_n); depende de f_u vía la covarianza => bridging)
        RIESGO  = prob., bajo la posterior, de que el estado terminal verdadero (CRH/CRNH) difiera del que
                  daría el punto estimado actual (reglas de X). Anula el valor de notas que no pueden decidirse.
  Afinidad calibrada      : q(n|u,t) = softmax_n( T * logit p_LTR(u,n) )  sobre las candidatas del evento
                            (probabilidad de que u elija n entre las candidatas; T se ajusta en validación).
  Tres reglas de combinación (todas con 1 parámetro que recorre de "solo afinidad" a "solo valor"):
     ev       score = log q + β·log(V + ε)        β=1 es la utilidad esperada  P(vota)·V ; β=0 es el LTR
     recorte  top-M por afinidad y dentro de ese corte se ordena por V   (M=K es el LTR; M=|cand| es V puro)
     pct      λ·pct(LTR) + (1-λ)·pct(ΔVar)        <- regla original, se mantiene como referencia
  Elección del punto de operación SIN mirar test: sobre eventos de validación NO usados para entrenar el LTR,
  con DOS criterios fijados de antemano (se reportan ambos en test):
     A) afinidad primero : máximo V@K sujeto a Recall@K >= tol · Recall@K(LTR)               (criterio de H2)
     B) consenso primero : máximo Recall@K sujeto a que el top-K no empeore el consenso respecto de una
                           asignación aleatoria: AporteMinoría@K >= Random y V@K >= Random      (nuevo, H3)
     (ΔVar no entra en B: Random tiene ΔVar alto porque elige notas casi sin votos, que el evaluador
      casi nunca elige; ninguna regla con Recall razonable lo alcanza, ver el póster/paper.)
  Además se guarda la sensibilidad del criterio A a tol y del B a qué métricas exige.
"""
import numpy as np
from scipy.special import logsumexp, ndtr

CRH_THR, CRNH_I, CRNH_M = 0.40, -0.05, -0.8         # reglas de estado de X (note_ratings.py)


class EstadoNotas:
    """Estadísticos suficientes de la ridge 2x2 de cada nota. A = M (como en midterm.py) y b = Σ x r."""

    def __init__(self, n, lam_b, lam_g, sigma2, prior_scale=1.0, umbral_crh=CRH_THR):
        self.a00 = np.full(n, lam_b * prior_scale)
        self.a01 = np.zeros(n)
        self.a11 = np.full(n, lam_g * prior_scale)
        self.b0 = np.zeros(n)
        self.b1 = np.zeros(n)
        self.sigma2 = sigma2
        self.umbral_crh = umbral_crh      # umbral 'Útil' en la escala del modelo propio (postura.py lo calibra)

    def add(self, g, f, r):
        """g: notas, f: postura del evaluador, r = y - mu - b_u. Solo evaluadores con postura conocida."""
        np.add.at(self.a00, g, 1.0)
        np.add.at(self.a01, g, f)
        np.add.at(self.a11, g, f * f)
        np.add.at(self.b0, g, r)
        np.add.at(self.b1, g, f * r)

    def posterior(self, idx):
        a, b, d = self.a00[idx], self.a01[idx], self.a11[idx]
        det = a * d - b * b
        i00, i01, i11 = d / det, -b / det, a / det
        m_b = i00 * self.b0[idx] + i01 * self.b1[idx]
        m_g = i01 * self.b0[idx] + i11 * self.b1[idx]
        s = self.sigma2
        return m_b, m_g, s * i00, s * i01, s * i11


def valor_decision(est, cand, f_u):
    """V = riesgo x ganancia relativa de información, para el evaluador con postura f_u sobre las notas `cand`."""
    m_b, m_g, c00, c01, c11 = est.posterior(cand)
    c00 = np.maximum(c00, 1e-18)
    s = np.sqrt(c00)
    thr_l = CRNH_I + CRNH_M * np.abs(m_g)
    thr_h = est.umbral_crh
    p_hi = 1.0 - ndtr((thr_h - m_b) / s)
    p_lo = ndtr((thr_l - m_b) / s)
    riesgo = np.where(m_b >= thr_h, 1.0 - p_hi, np.where(m_b <= thr_l, 1.0 - p_lo, p_hi + p_lo))
    sx0 = c00 + c01 * f_u
    xsx = c00 + 2.0 * f_u * c01 + f_u * f_u * c11
    ganancia = (sx0 * sx0 / (est.sigma2 + xsx)) / c00
    return riesgo * ganancia, ganancia, riesgo


# ---------------------------------------------------------------------------
# Afinidad calibrada y reglas de combinación
# ---------------------------------------------------------------------------
def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def calibrar_T(eventos, grilla=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)):
    """T que maximiza la log-verosimilitud de la nota efectivamente evaluada bajo softmax(T·logit)."""
    ll = []
    for T in grilla:
        ll.append(sum(T * e["logit"][e["pos"]] - logsumexp(T * e["logit"]) for e in eventos) / max(len(eventos), 1))
    k = int(np.argmax(ll))
    return float(grilla[k]), dict(zip(grilla, ll))


def pct(s):
    r = np.empty(len(s))
    r[np.argsort(s, kind="stable")] = np.arange(len(s))
    return r / max(len(s) - 1, 1)


def puntaje(familia, param, lg, V, dvar, T=1.0, eps_rel=0.01, jit=None):
    """Puntaje de cada candidata. lg = logit del LTR; V = valor de decisión; dvar = ΔVar original (solo 'pct')."""
    jit = 0.0 if jit is None else jit
    if familia == "ltr":
        return lg + jit
    if familia == "ev":                                    # utilidad esperada generalizada
        logq = T * lg - logsumexp(T * lg)
        eps = eps_rel * float(V.mean()) + 1e-30
        return logq + param * np.log(V + eps) + jit
    if familia == "recorte":                               # corte por afinidad y reordenar por valor
        M = int(min(param, len(lg)))
        corte = np.argpartition(-lg, M - 1)[:M] if M < len(lg) else np.arange(len(lg))
        s = pct(lg) * 1e-3 + jit                           # fuera del corte: orden por afinidad
        vc = V[corte]
        s[corte] = 1.0 + vc / (vc.max() + 1e-300) + 1e-6 * pct(lg)[corte]
        return s
    if familia == "pct":                                   # regla original de midterm.py
        return param * pct(lg) + (1 - param) * pct(dvar) + jit
    if familia == "valor":
        return V + jit
    raise ValueError(familia)


def _topk(s, K):
    k = min(K, len(s))
    top = np.argpartition(-s, k - 1)[:k]
    return top[np.argsort(-s[top])]


def barrido(eventos, configs, K, T, eps_rel, rng):
    """Recall@K, valor V, AporteMinoría y ΔVar medios del top-K de cada (familia, parámetro) en validación.

    Cada evento trae: logit (LTR), V, dvar, pos y, si existen, ap (aporte a la minoría por candidata) y lado
    (True si el evaluador tiene postura conocida; AporteMinoría solo se promedia sobre esos eventos).
    La primera fila es 'random': valor ESPERADO exacto de un top-K aleatorio (media sobre las candidatas)."""
    con_lado = [e for e in eventos if "ap" in e and e.get("lado", True)]
    filas = [dict(familia="random", param=np.nan, K=K,
                  recall=float(np.mean([min(K, len(e["V"])) / len(e["V"]) for e in eventos])),
                  valor=float(np.mean([e["V"].mean() for e in eventos])),
                  aporte=float(np.mean([e["ap"].mean() for e in con_lado])) if con_lado else np.nan,
                  dvar=float(np.mean([e["dvar"].mean() for e in eventos])))]
    for fam, par in [("ltr", None)] + list(configs):
        hits, vals, aps, dvs = [], [], [], []
        for e in eventos:
            s = puntaje(fam, par, e["logit"], e["V"], e["dvar"], T, eps_rel, rng.random(len(e["V"])) * 1e-9)
            rank = 1 + int((s > s[e["pos"]]).sum())
            top = _topk(s, K)
            hits.append(rank <= K)
            vals.append(e["V"][top].mean())
            dvs.append(e["dvar"][top].mean())
            if "ap" in e and e.get("lado", True):
                aps.append(e["ap"][top].mean())
        filas.append(dict(familia=fam, param=np.nan if par is None else float(par), K=K,
                          recall=float(np.mean(hits)), valor=float(np.mean(vals)),
                          aporte=float(np.mean(aps)) if aps else np.nan, dvar=float(np.mean(dvs))))
    return filas


def _familias(filas):
    return sorted({f["familia"] for f in filas} - {"ltr", "random"})


def _elige_afinidad(filas, tol):
    """Criterio A. Por familia: máximo valor sujeto a recall >= tol * recall(LTR); si ninguno cumple, el de mayor recall."""
    r_ltr = [f for f in filas if f["familia"] == "ltr"][0]["recall"]
    out = {}
    for fam in _familias(filas):
        c = [f for f in filas if f["familia"] == fam]
        ok = [f for f in c if f["recall"] >= tol * r_ltr]
        out[fam] = max(ok, key=lambda f: f["valor"]) if ok else max(c, key=lambda f: f["recall"])
    return out, r_ltr


def _elige_consenso(filas, metricas):
    """Criterio B. Por familia: máximo recall entre los parámetros cuyo top-K iguala o supera a Random en TODAS las
    `metricas` (consenso); si ninguno cumple, el de mayor valor en la primera métrica."""
    ref = [f for f in filas if f["familia"] == "random"][0]
    cumple = lambda f: all(f[m] >= ref[m] for m in metricas)       # NaN -> no cumple
    out = {}
    for fam in _familias(filas):
        c = [f for f in filas if f["familia"] == fam]
        ok = [f for f in c if cumple(f)]
        out[fam] = (max(ok, key=lambda f: (f["recall"], f["aporte"], f["valor"])) if ok
                    else max(c, key=lambda f: f[metricas[0]]))
    return out, ref, cumple


def elegir(filas, tol):
    """Criterio A (afinidad primero, el de H2). Marca cumple_tol / elegido en las filas."""
    best, r_ltr = _elige_afinidad(filas, tol)
    for f in filas:
        if f["familia"] in best:
            f["elegido"] = int(f is best[f["familia"]])
            f["cumple_tol"] = int(f["recall"] >= tol * r_ltr)
    return {fam: b["param"] for fam, b in best.items()}, r_ltr


def elegir_consenso(filas, metricas=("aporte", "valor")):
    """Criterio B (consenso primero). Marca cumple_consenso / elegido_consenso en las filas (también en LTR)."""
    best, ref, cumple = _elige_consenso(filas, metricas)
    for f in filas:
        if f["familia"] == "random":
            continue
        f["cumple_consenso"] = int(cumple(f))
        if f["familia"] in best:
            f["elegido_consenso"] = int(f is best[f["familia"]])
    return {fam: b["param"] for fam, b in best.items()}, ref


def sensibilidad(filas, tols=(0.8, 0.85, 0.9, 0.95), metricas_b=(("aporte",), ("aporte", "valor"))):
    """Qué parámetro elegiría cada criterio con otras tolerancias / exigencias (sin tocar las marcas)."""
    out = []
    for tol in tols:
        best, _ = _elige_afinidad(filas, tol)
        for fam, b in best.items():
            out.append(dict(criterio="A_afinidad", exigencia=f"recall>={tol:g}xLTR", familia=fam, param=b["param"],
                            recall=b["recall"], valor=b["valor"], aporte=b["aporte"], dvar=b["dvar"]))
    for mets in metricas_b:
        best, _, _ = _elige_consenso(filas, mets)
        for fam, b in best.items():
            out.append(dict(criterio="B_consenso", exigencia=">=Random en " + "+".join(mets), familia=fam,
                            param=b["param"], recall=b["recall"], valor=b["valor"], aporte=b["aporte"], dvar=b["dvar"]))
    return out


def seleccionar(eventos, betas, recortes, lambdas, K, tol, eps_rel, seed=0, metricas_consenso=("aporte", "valor"),
                tols_sens=(0.8, 0.85, 0.9, 0.95)):
    """Calibra T, recorre las tres familias y elige el punto de operación de cada una con los dos criterios
    (solo validación)."""
    rng = np.random.default_rng(seed)
    T, ll = calibrar_T(eventos)
    configs = ([("ev", b) for b in betas] + [("recorte", m) for m in recortes] + [("pct", l) for l in lambdas])
    filas = barrido(eventos, configs, K, T, eps_rel, rng)
    elegido, r_ltr = elegir(filas, tol)
    elegido_c, ref = elegir_consenso(filas, metricas_consenso)
    sens = sensibilidad(filas, tols_sens)
    return dict(T=T, ll_T=ll, filas=filas, elegido=elegido, recall_ltr_val=r_ltr, elegido_c=elegido_c,
                ref_random=ref, metricas_consenso=metricas_consenso, sensibilidad=sens)


# ---------------------------------------------------------------------------
# Figura
# ---------------------------------------------------------------------------
def _marcas(ax, fk, etq, met, marker, ms, txt_off):
    """Dibuja los puntos elegidos (estrella = criterio A, rombo = criterio B) y sus etiquetas sin solaparse."""
    for j, (m, txt) in enumerate(etq.items()):
        if m in fk:
            y = max(fk[m][met], 1e-8) if met == "valor_decision" else fk[m][met]
            ax.plot(fk[m]["recall"], y, marker, color="black", mfc="black" if marker == "*" else "white",
                    mew=1.3, ms=ms, zorder=5)
            if txt:
                dx, dy = txt_off[j % len(txt_off)]
                ax.annotate(txt, (fk[m]["recall"], y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                            ha="right" if dx < 0 else "left")


def figura_pareto(filas, curvas, K, ruta_png, ruta_pdf=None, elegidos=(), elegidos_c=None):
    """filas: dicts de midterm_resultados (modelo, K, recall, valor_decision). curvas: {titulo: [modelos]}.
    elegidos: {modelo: etiqueta} del criterio A (★); elegidos_c: ídem del criterio B (◇)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fk = {f["modelo"]: f for f in filas if f["K"] == K}
    col = ["#2a78d6", "#eb6834", "#4a9d5b", "#8a5fbf"]
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    for (tit, ms), c in zip(curvas.items(), col):
        ms = [m for m in ms if m in fk and "recall" in fk[m]]
        if ms:
            ax.plot([fk[m]["recall"] for m in ms], [max(fk[m]["valor_decision"], 1e-8) for m in ms], "-o", ms=4.5, lw=1.6, color=c, label=tit)
    for m, lab in [("random", "Random"), ("most_popular", "Most Popular"), ("ltr", "LTR"), ("valor", "Valor puro")]:
        if m in fk and "recall" in fk[m]:
            ax.plot(fk[m]["recall"], max(fk[m]["valor_decision"], 1e-8), "s", color="#898781", ms=6)
            ax.annotate(lab, (fk[m]["recall"], max(fk[m]["valor_decision"], 1e-8)), xytext=(5, -10), textcoords="offset points", fontsize=8)
    if "random" in fk:
        ax.axhline(fk["random"]["valor_decision"], color="#898781", ls=":", lw=1)
    etq = elegidos if isinstance(elegidos, dict) else {m: "" for m in elegidos}
    _marcas(ax, fk, etq, "valor_decision", "*", 13, [(-6, -14), (-6, 8), (8, -14)])
    if elegidos_c:
        _marcas(ax, fk, elegidos_c, "valor_decision", "D", 7, [(8, 4), (8, -12), (-8, 6)])
    if "observado" in fk:
        ax.axhline(fk["observado"]["valor_decision"], color="#eb6834", ls="--", lw=1)
        ax.text(ax.get_xlim()[0], fk["observado"]["valor_decision"], " observado", ha="left", va="top", fontsize=8, color="#eb6834")
    ax.set_xlabel(f"Recall@{K} (afinidad)")
    ax.set_ylabel(f"Valor de decisión@{K}")
    ax.set_yscale("log")
    sub = "★ = criterio A (afinidad), ◇ = criterio B (consenso)" if elegidos_c else "★ = punto elegido en validación"
    ax.set_title(f"Compromiso afinidad vs. valor para el consenso\n({sub}; ··· = Random)", fontsize=10, loc="left")
    ax.grid(color="#e6e5e0", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=200)
    if ruta_pdf:
        fig.savefig(ruta_pdf)
    plt.close(fig)


def figura_paneles(filas, curvas, K, ruta_png, ruta_pdf=None, elegidos=(), elegidos_c=None):
    """Mismas curvas, pero con las métricas que NO usan el riesgo de decisión: aporte a la minoría y reducción de varianza."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fk = {f["modelo"]: f for f in filas if f["K"] == K}
    col = ["#2a78d6", "#eb6834", "#4a9d5b", "#8a5fbf"]
    etq = elegidos if isinstance(elegidos, dict) else {m: "" for m in elegidos}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, met, ylab in [(axes[0], "aporte_minoria", f"Aporte al lado minoritario@{K}"),
                          (axes[1], "reduccion_var", f"Reducción de varianza (ΔVar)@{K}")]:
        for (tit, ms), c in zip(curvas.items(), col):
            ms = [m for m in ms if m in fk and "recall" in fk[m]]
            ax.plot([fk[m]["recall"] for m in ms], [fk[m][met] for m in ms], "-o", ms=4, lw=1.5, color=c, label=tit)
        for m, lab in [("random", "Random"), ("most_popular", "Most Popular"), ("ltr", "LTR")]:
            if m in fk and "recall" in fk[m]:
                ax.plot(fk[m]["recall"], fk[m][met], "s", color="#898781", ms=6)
                ax.annotate(lab, (fk[m]["recall"], fk[m][met]), xytext=(5, -10), textcoords="offset points", fontsize=8)
        if "random" in fk:
            ax.axhline(fk["random"][met], color="#898781", ls=":", lw=1)
        _marcas(ax, fk, {m: "" for m in etq}, met, "*", 13, [(0, 0)])
        if elegidos_c:
            _marcas(ax, fk, {m: "" for m in elegidos_c}, met, "D", 7, [(0, 0)])
        if "observado" in fk:
            ax.axhline(fk["observado"][met], color="#eb6834", ls="--", lw=1)
            ax.text(ax.get_xlim()[1], fk["observado"][met], "observado ", ha="right", va="bottom", fontsize=8, color="#eb6834")
        ax.set_xlabel(f"Recall@{K} (afinidad)")
        ax.set_ylabel(ylab)
        ax.grid(color="#e6e5e0", lw=0.6)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    sub = "★ = criterio A, ◇ = criterio B" if elegidos_c else "★ = punto elegido en validación"
    fig.suptitle(f"Las mismas curvas con métricas que no usan V ({sub}; ··· = Random)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=200)
    if ruta_pdf:
        fig.savefig(ruta_pdf)
    plt.close(fig)
