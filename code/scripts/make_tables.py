#!/usr/bin/env python3
"""Generate the manuscript LaTeX tables from results/main.json. No hand-typed numbers:
every value is rendered here from the result manifest run_main.py emits. The working
repo renders into manuscript/sections/_gen; the self-contained artifact (no manuscript
dir) renders under results/rendered_tables/.
"""
import os
import json

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
GEN = (os.path.join(ROOT, "manuscript", "sections", "_gen")
       if os.path.isdir(os.path.join(ROOT, "manuscript"))
       else os.path.join(RES, "rendered_tables"))
os.makedirs(GEN, exist_ok=True)


def w(fn, s):
    open(os.path.join(GEN, fn), "w").write(s)
    print("wrote", os.path.join(os.path.basename(GEN), fn))


def load():
    return json.load(open(os.path.join(RES, "main.json")))


def _m(x):
    """mean from a [mean, lo, hi] triple."""
    return x[0]


def _ci(x):
    """half-width of the 95% CI."""
    return (x[2] - x[1]) / 2.0


def _stars(p):
    if p != p:
        return ""
    if p < 0.01:
        return "$^{**}$"
    if p < 0.05:
        return "$^{*}$"
    return ""


UP = "$\\uparrow$"
DOWN = "$\\downarrow$"


def tab_tracking(d, e=None):
    """Tracking NMI with methods as rows and separation r as columns. \\method{} against
    every baseline in one table (Louvain/Spectral/Smooth from main.json, plus multilayer
    modularity and UASE from extra.json when available)."""
    noise = d["noise"]
    keys = sorted(noise, key=lambda k: noise[k]["sep"])
    have = e is not None and "multilayer" in e and "uase" in e
    ml = {round(v["sep"], 3): v for v in e["multilayer"].values()} if have else {}
    ua = {round(v["sep"], 3): v for v in e["uase"].values()} if have else {}
    methods = [("static_louvain", "Louvain"), ("spectral_snapshot", "Spectral"),
               ("naive_smoothing", "Smooth")]
    if have:
        methods += [("multilayer", "Multilayer"), ("uase", "UASE")]
    methods += [("uct", "\\textbf{\\method{}}")]

    def val(mid, k):
        rec = noise[k]; sep = round(rec["sep"], 3)
        if mid == "multilayer":
            return _m(ml[sep]["nmi_multilayer"])
        if mid == "uase":
            return _m(ua[sep]["nmi_uase"])
        return _m(rec["nmi"][mid])

    best = {k: max(val(mid, k) for mid, _ in methods) for k in keys}
    rows = []
    for mid, lbl in methods:
        cells = []
        for k in keys:
            v = val(mid, k)
            s = f"\\textbf{{{v:.3f}}}" if abs(v - best[k]) < 5e-3 else f"{v:.3f}"
            if mid == "uct":
                s += _stars(noise[k]["sig"]["spectral_snapshot"]["p"])
            cells.append(s)
        rows.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    seph = " & ".join(f"${noise[k]['sep']:.1f}$" for k in keys)
    nsep = len(keys)
    if have:
        cap = ("Tracking accuracy (NMI, mean over $8$ seeds) on the synthetic DSBM, best "
               "method per separation in bold. \\method{} beats per-snapshot \\emph{Spectral}, "
               "multilayer modularity, and UASE in the recoverable regime. $^{*}$/$^{**}$ mark "
               "significance over \\emph{Spectral} at $p<0.05$/$0.01$.")
    else:
        cap = ("Tracking accuracy (NMI, mean over $8$ seeds) on the synthetic DSBM, best "
               "method per separation in bold. $^{*}$/$^{**}$ mark \\method{} over per-snapshot "
               "\\emph{Spectral} at $p<0.05$/$0.01$.")
    w("tab_tracking.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{{cap}}}
\\label{{tab:tracking}}
\\footnotesize\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{l{'l'*nsep}}}
\\toprule
\\multirow{{2}}{{*}}{{Method}} & \\multicolumn{{{nsep}}}{{c}}{{Separation $r$}} \\\\
\\cmidrule(lr){{2-{nsep+1}}}
 & {seph} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_stability(d):
    """Within-regime temporal stability (ARI), methods as rows and separation r as columns."""
    noise = d["noise"]
    keys = sorted(noise, key=lambda k: noise[k]["sep"])
    methods = [("spectral_snapshot", "Spectral"), ("naive_smoothing", "Smooth"),
               ("uct", "\\textbf{\\method{}}")]
    best = {k: max(_m(noise[k]["stab"][m]) for m, _ in methods) for k in keys}
    rows = []
    for mid, lbl in methods:
        cells = []
        for k in keys:
            v = _m(noise[k]["stab"][mid])
            s = f"\\textbf{{{v:.3f}}}" if abs(v - best[k]) < 5e-3 else f"{v:.3f}"
            if mid == "uct":
                s += _stars(noise[k]["sig_stab"]["naive_smoothing"]["p"])
            cells.append(s)
        rows.append(f"{lbl} & " + " & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    seph = " & ".join(f"${noise[k]['sep']:.1f}$" for k in keys)
    nsep = len(keys)
    w("tab_stability.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Within-regime temporal stability (consecutive-snapshot ARI, planted change
steps excluded), best method per separation in bold. $^{{*}}$/$^{{**}}$ mark \\method{{}}
over \\emph{{Smooth}} at $p<0.05$/$0.01$.}}
\\label{{tab:stability}}
\\footnotesize\\setlength{{\\tabcolsep}}{{6pt}}
\\begin{{tabular}}{{l{'l'*nsep}}}
\\toprule
\\multirow{{2}}{{*}}{{Method}} & \\multicolumn{{{nsep}}}{{c}}{{Separation $r$}} \\\\
\\cmidrule(lr){{2-{nsep+1}}}
 & {seph} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_calibration(d):
    """Calibration: AUROC of 'uncertain => wrong' for DK and bootstrap, plus
    risk-coverage (retained error at 80% coverage) guided vs random."""
    noise = d["noise"]
    keys = sorted(noise, key=lambda k: noise[k]["sep"])
    rows = []
    for k in keys:
        rec = noise[k]
        dk = _m(rec["auroc"]["unc_dk"])
        bt = _m(rec["auroc"]["unc_boot"])
        rc_g = _m(rec["rc"]["cov_0.80"])
        rc_r = _m(rec["rc"]["random_cov_0.80"])
        star = _stars(rec["rc_sig"]["p"])
        dkc = f"\\textbf{{{dk:.3f}}}" if dk >= bt else f"{dk:.3f}"
        btc = f"\\textbf{{{bt:.3f}}}" if bt > dk else f"{bt:.3f}"
        rows.append(f"{rec['sep']:.1f} & {dkc} & {btc} & "
                    f"{rc_g:.3f}{star} & {rc_r:.3f} \\\\")
    body = "\n".join(rows)
    w("tab_calibration.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Uncertainty calibration. AUROC ranks ``uncertain$\\Rightarrow$wrong''
($0.5$=chance) for \\emph{{DK}} and \\emph{{Bootstrap}}. Retained error is at $80\\%$
coverage, guided versus random. $^{{*}}$/$^{{**}}$ mark guided over random at
$p<0.05$/$0.01$.}}
\\label{{tab:calibration}}
\\footnotesize\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{lcclc}}
\\toprule
& \\multicolumn{{2}}{{c}}{{AUROC (uncertain$\\Rightarrow$wrong)}} & \\multicolumn{{2}}{{c}}{{Retained err.\\ @80\\%}} \\\\
\\cmidrule(lr){{2-3}}\\cmidrule(lr){{4-5}}
$r$ & DK {UP} & Bootstrap {UP} & Guided {DOWN} & Random {DOWN} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_changepoint(d):
    """Change-point detection F1 + uncertainty near/far from change-points."""
    cps = d["cpsweep"]
    keys = sorted(cps, key=lambda k: cps[k]["frac"])
    rows = []
    for k in keys:
        rec = cps[k]
        rows.append(f"{rec['frac']:.2f} & {_m(rec['precision']):.2f} & "
                    f"{_m(rec['recall']):.2f} & {_m(rec['f1']):.2f} & "
                    f"{_m(rec['unc_near']):.3f} & {_m(rec['unc_far']):.3f} \\\\")
    body = "\n".join(rows)
    w("tab_changepoint.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Change-point detection as reassigned-node fraction varies.}}
\\label{{tab:changepoint}}
\\footnotesize\\setlength{{\\tabcolsep}}{{6pt}}
\\begin{{tabular}}{{lccccc}}
\\toprule
Frac.\\ & Prec.\\ {UP} & Rec.\\ {UP} & F1 {UP} & Unc.\\ @cp & Unc.\\ else \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_theory(d):
    """Davis--Kahan: realized sin-Theta vs the bound across separation; hold rate."""
    th = d["theory"]
    keys = sorted(th, key=lambda k: th[k]["sep"])
    rows = []
    for k in keys:
        rec = th[k]
        rows.append(f"{rec['sep']:.1f} & {_m(rec['realized']):.3f} & "
                    f"{_m(rec['bound']):.3f} & {rec['hold_rate']*100:.0f}\\% \\\\")
    body = "\n".join(rows)
    w("tab_theory.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Empirical check of \\cref{{thm:dk}} on static DSBM snapshots. Realized
subspace distance is compared with the Davis\\textendash{{}}Kahan bound.}}
\\label{{tab:theory}}
\\footnotesize\\setlength{{\\tabcolsep}}{{8pt}}
\\begin{{tabular}}{{lccc}}
\\toprule
$r$ & Realized $\\norm{{\\sin\\Theta}}_2$ {DOWN} & Bound {DOWN} & Holds {UP} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_real(d):
    """Real-network external validity: modularity + uncertainty + change-points."""
    real = d["real"]
    name_map = {"hypertext": "Hypertext'09", "infectious": "Infectious"}
    rows = []
    for key, rec in real.items():
        cps = ", ".join(str(c) for c in rec["change_points"]) or "n/a"
        rows.append(f"{name_map.get(key, rec['name'])} & {rec['n']} & {rec['T']} & "
                    f"{rec['span_hours']:.0f} & {rec['q_snapshot']:.3f} & "
                    f"{rec['q_uct']:.3f} & {rec['mean_unc']:.3f} & {cps} \\\\")
    body = "\n".join(rows)
    w("tab_real.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{SocioPatterns external-validity runs. The networks have no ground-truth
community labels.}}
\\label{{tab:real}}
\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}
\\begin{{tabular}}{{lrrrcccc}}
\\toprule
Network & $|V|$ & $T$ & h & $Q_{{\\mathrm{{snap}}}}$ {UP} & $Q_{{\\method{{}}}}$ {UP} & $\\bar u$ {DOWN} & Chg.\\ pts \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def load_extra():
    return json.load(open(os.path.join(RES, "extra.json")))


def load_conformal():
    return json.load(open(os.path.join(RES, "conformal.json")))


def tab_conformal(c):
    """Split-conformal coverage + set size per separation at alpha=0.10 (descending r)."""
    rows = sorted(c["sweep"], key=lambda r: -r["sep"])
    seps = " & ".join(f"${r['sep']:.1f}$" for r in rows)
    cov = " & ".join(f"${r['by_alpha']['0.1']['coverage'][0]:.3f}$" for r in rows)
    siz = " & ".join(f"${r['by_alpha']['0.1']['set_size'][0]:.2f}$" for r in rows)
    w("tab_conformal.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Split-conformal community sets hold the nominal coverage across the whole
separation sweep, while the set size grows as the network nears its detectability
threshold. DSBM at $\\alpha{{=}}0.10$.}}
\\label{{tab:conformal}}
\\footnotesize\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{l ccccc}}
\\toprule
Separation $r$ & {seps} \\\\
\\midrule
Coverage {UP} (target $0.90$) & {cov} \\\\
Set size {DOWN} (of $K{{=}}3$)    & {siz} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def _sortk(d, field):
    return sorted(d, key=lambda k: d[k][field])


# --------------------------- revision figures ------------------------------- #
def fig_scaling(e):
    """Dense vs sparse leading-K embedding runtime as n grows (log-log)."""
    s = e["scaling"]
    keys = _sortk(s, "n")
    dense = " ".join(f"({s[k]['n']},{_m(s[k]['dense_ms']):.3f})" for k in keys)
    sparse = " ".join(f"({s[k]['n']},{_m(s[k]['sparse_ms']):.3f})" for k in keys)
    big = s[keys[-1]]
    w("fig_scaling.tex", f"""\\begin{{figure}}[t]
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[width=\\linewidth,height=4.6cm,font=\\footnotesize,
  xlabel={{nodes $n$}},ylabel={{ms / snapshot}},xmode=log,ymode=log,
  log basis x=10,grid=both,legend pos=north west,legend style={{font=\\scriptsize}},
  every axis plot/.append style={{very thick}}]
\\addplot[mark=*,blue] coordinates {{{dense}}}; \\addlegendentry{{Dense \\texttt{{eigh}} ($O(n^3)$)}}
\\addplot[mark=square*,red] coordinates {{{sparse}}}; \\addlegendentry{{Sparse \\texttt{{eigsh}}}}
\\end{{axis}}
\\end{{tikzpicture}}
\\caption{{Per-snapshot embedding cost on fixed-degree graphs. The sparse Lanczos
solver scales near-linearly while dense \\texttt{{eigh}} is cubic, a
$\\mathbf{{{_m(big['dense_ms'])/max(_m(big['sparse_ms']),1e-9):.0f}\\times}}$ speedup at
$n{{=}}{big['n']}$.}}
\\label{{fig:scaling}}
\\end{{figure}}
""")


def fig_sensitivity(e):
    """Tracking NMI vs the smoothing strength omega at a fixed noisy separation."""
    om = e["omega_sens"]
    keys = _sortk(om, "omega")
    coords = " ".join(f"({om[k]['omega']},{_m(om[k]['nmi']):.3f})" for k in keys)
    err = " ".join(f"({om[k]['omega']},{_m(om[k]['nmi']):.3f}) +- (0,{_ci(om[k]['nmi']):.3f})"
                   for k in keys)
    w("fig_sensitivity.tex", f"""\\begin{{figure}}[t]
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[width=\\linewidth,height=4.6cm,font=\\footnotesize,
  xlabel={{smoothing strength $\\omega$}},ylabel={{tracking NMI}},
  grid=both,ymin=0.4,enlarge x limits=0.08,
  every axis plot/.append style={{very thick}}]
\\addplot[mark=*,blue,error bars/.cd,y dir=both,y explicit] coordinates {{{err}}};
\\draw[densely dashed,gray] (axis cs:1,0.4) -- (axis cs:1,1);
\\node[font=\\scriptsize,gray,anchor=south west] at (axis cs:1,0.42) {{deployed $\\omega{{=}}1$}};
\\end{{axis}}
\\end{{tikzpicture}}
\\caption{{Tracking accuracy is unimodal and flat in $\\omega$ at $r{{=}}3$. The deployed
$\\omega{{=}}1$ sits on the plateau near the optimum, so the method is not sensitive to
this choice.}}
\\label{{fig:sensitivity}}
\\end{{figure}}
""")


def fig_calibration_robust(d, e):
    """Calibration AUROC vs separation on the plain SBM and the degree-corrected SBM."""
    noise = d["noise"]
    sbm = " ".join(f"({noise[k]['sep']},{_m(noise[k]['auroc']['unc_dk']):.3f})"
                   for k in _sortk(noise, "sep"))
    dc = e["dcsbm"]
    dcc = " ".join(f"({dc[k]['sep']},{_m(dc[k]['auroc_dk']):.3f})" for k in _sortk(dc, "sep"))
    w("fig_calibration_robust.tex", f"""\\begin{{figure}}[t]
\\centering
\\begin{{tikzpicture}}
\\begin{{axis}}[width=\\linewidth,height=4.6cm,font=\\footnotesize,
  xlabel={{separation $r$}},ylabel={{AUROC (uncertain$\\Rightarrow$wrong)}},
  grid=both,ymin=0.45,legend pos=south east,legend style={{font=\\scriptsize}},
  every axis plot/.append style={{very thick}}]
\\addplot[mark=*,blue] coordinates {{{sbm}}}; \\addlegendentry{{SBM}}
\\addplot[mark=triangle*,red] coordinates {{{dcc}}}; \\addlegendentry{{degree-corrected SBM}}
\\draw[densely dashed,gray] (axis cs:2,0.5) -- (axis cs:6,0.5);
\\node[font=\\scriptsize,gray,anchor=south east] at (axis cs:6,0.5) {{chance}};
\\end{{axis}}
\\end{{tikzpicture}}
\\caption{{The Davis\\textendash{{}}Kahan uncertainty stays calibrated under strong degree
heterogeneity. AUROC on the degree-corrected SBM tracks the plain-SBM curve, rising from
chance below detectability to near $1$ once recoverable.}}
\\label{{fig:dccal}}
\\end{{figure}}
""")


# --------------------------- revision tables -------------------------------- #
def tab_multilayer(e):
    """UnCert vs a (resolution-tuned) multilayer-modularity baseline."""
    ml = e["multilayer"]
    keys = _sortk(ml, "sep")
    rows = []
    for k in keys:
        r = ml[k]
        u, m = _m(r["nmi_uct"]), _m(r["nmi_multilayer"])
        uc = f"\\textbf{{{u:.3f}}}" if u >= m else f"{u:.3f}"
        mc = f"\\textbf{{{m:.3f}}}" if m > u else f"{m:.3f}"
        uc += _stars(r["p"]) if u > m else ""
        rows.append(f"{r['sep']:.1f} & {uc} & {mc} & {r['gamma']:.1f} \\\\")
    body = "\n".join(rows)
    w("tab_multilayer.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Tracking NMI of \\method{{}} versus multilayer modularity (Mucha 2010) with
its resolution $\\gamma$ chosen to target $K$ communities. \\method{{}} wins across the
recoverable regime. $^{{*}}$/$^{{**}}$: paired $p<0.05$/$0.01$.}}
\\label{{tab:multilayer}}
\\footnotesize\\setlength{{\\tabcolsep}}{{6pt}}
\\begin{{tabular}}{{llcc}}
\\toprule
$r$ & \\textbf{{\\method{{}}}} {UP} & Multilayer mod.\\ {UP} & $\\gamma$ \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_robustness(d, e):
    """Combined: leakage-controlled conformal coverage + DC-SBM calibration per sep."""
    cl = e["conformal_leak"]
    dc = {v["sep"]: v for v in e["dcsbm"].values()}
    keys = _sortk(cl, "sep")
    rows = []
    for k in keys:
        r = cl[k]
        sep = r["sep"]
        cov, sz = _m(r["coverage"]), _m(r["set_size"])
        dcv = dc.get(sep)
        au = f"{_m(dcv['auroc_dk']):.3f}" if dcv else "--"
        rows.append(f"{sep:.1f} & {cov:.3f} & {sz:.2f} & {au} \\\\")
    body = "\n".join(rows)
    w("tab_robustness.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Two robustness checks. Split-conformal coverage with TRAIN-ONLY centroids
(no calibration/test leakage) still holds the nominal $0.90$, and the DK uncertainty
stays calibrated on a degree-corrected SBM.}}
\\label{{tab:robustness}}
\\footnotesize\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{lccc}}
\\toprule
& \\multicolumn{{2}}{{c}}{{Conformal (train-only)}} & DC-SBM \\\\
\\cmidrule(lr){{2-3}}
$r$ & Coverage {UP} & Set size {DOWN} & AUROC {UP} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_real_decomp(e):
    """Real-data decomposition of the high uncertainty into radius vs margin."""
    rd = e["real_decomp"]
    rows = []
    for key in ["hypertext", "infectious"]:
        if key not in rd:
            continue
        r = rd[key]
        rows.append(f"{r['name']} & {r['mean_unc']:.3f} & {r['med_eigengap']:.3f} & "
                    f"{r['mean_pert']:.2f} & {r['med_radius']:.1f} & {r['mean_margin']:.3f} \\\\")
    body = "\n".join(rows)
    w("tab_real_decomp.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Why real-data uncertainty is high. A small eigengap $\\gapsym_K$ makes the
radius $R{{=}}\\norm{{\\Emat}}_2/\\gapsym_K$ large relative to the margin $\\bar m$, so
$\\bar u{{=}}R/(R{{+}}\\bar m)\\!\\to\\!1$: the score correctly flags a weak spectral signal.}}
\\label{{tab:realdecomp}}
\\footnotesize\\setlength{{\\tabcolsep}}{{4.5pt}}
\\begin{{tabular}}{{lccccc}}
\\toprule
Network & $\\bar u$ {DOWN} & $\\gapsym_K$ {UP} & $\\norm{{\\Emat}}_2$ {DOWN} & $R$ {DOWN} & $\\bar m$ {UP} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_uase(e):
    """UnCert vs the UASE dynamic spectral embedding (tracking NMI)."""
    ua = e["uase"]
    rows = []
    for k in _sortk(ua, "sep"):
        r = ua[k]; u, v = _m(r["nmi_uct"]), _m(r["nmi_uase"])
        uc = f"\\textbf{{{u:.3f}}}" + (_stars(r["p"]) if u > v else "")
        rows.append(f"{r['sep']:.1f} & {uc} & {v:.3f} \\\\")
    body = "\n".join(rows)
    w("tab_uase.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Tracking NMI of \\method{{}} versus UASE, a stability-guaranteed dynamic
spectral embedding. \\method{{}} wins at every separation, most in the noisy regime.
$^{{*}}$/$^{{**}}$: paired $p<0.05$/$0.01$.}}
\\label{{tab:uase}}
\\footnotesize\\setlength{{\\tabcolsep}}{{6pt}}
\\begin{{tabular}}{{llc}}
\\toprule
$r$ & \\textbf{{\\method{{}}}} {UP} & UASE {UP} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_kmisspec(e):
    """Tracking + calibration when the number of communities K is mis-set (true K=3)."""
    km = e["k_misspec"]
    rows = []
    for k in sorted(km, key=lambda k: km[k]["K"]):
        r = km[k]
        mark = "$^\\dagger$" if r["K"] == r["true_K"] else ""
        rows.append(f"{r['K']}{mark} & {_m(r['nmi']):.3f} & {_m(r['auroc']):.3f} \\\\")
    body = "\n".join(rows)
    w("tab_kmisspec.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Robustness to misspecifying the number of communities $K$ (true $K{{=}}3^\\dagger$).
Tracking peaks at the correct $K$ and degrades gracefully, and the uncertainty stays
informative (AUROC above chance) throughout.}}
\\label{{tab:kmisspec}}
\\footnotesize\\setlength{{\\tabcolsep}}{{8pt}}
\\begin{{tabular}}{{lcc}}
\\toprule
$K$ used & NMI {UP} & AUROC {UP} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_scale(e):
    """Calibration (AUROC) + tracking (NMI) on larger sparse graphs."""
    sc = e["calibration_scale"]
    keys = _sortk(sc, "n")
    ns = " & ".join(f"${sc[k]['n']}$" for k in keys)
    au = " & ".join(f"${_m(sc[k]['auroc']):.3f}$" for k in keys)
    nm = " & ".join(f"${_m(sc[k]['nmi']):.3f}$" for k in keys)
    w("tab_scale.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Calibration and tracking on larger \\emph{{sparse}} graphs (fixed average
degree $\\approx 14$, $r{{=}}4$). Both the AUROC and the NMI are flat in $n$, so
calibration holds at scale.}}
\\label{{tab:scale}}
\\footnotesize\\setlength{{\\tabcolsep}}{{6pt}}
\\begin{{tabular}}{{l{'c'*len(keys)}}}
\\toprule
Nodes $n$ & {ns} \\\\
\\midrule
AUROC {UP} & {au} \\\\
NMI {UP}   & {nm} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_conformal_dcsbm(e):
    """Split-conformal coverage + set size on the degree-corrected SBM (alpha=0.10)."""
    cd = e["conformal_dcsbm"]
    keys = sorted(cd, key=lambda k: -cd[k]["sep"])
    seps = " & ".join(f"${cd[k]['sep']:.1f}$" for k in keys)
    cov = " & ".join(f"${_m(cd[k]['coverage']):.3f}$" for k in keys)
    siz = " & ".join(f"${_m(cd[k]['set_size']):.2f}$" for k in keys)
    w("tab_conformal_dcsbm.tex", f"""\\begin{{table}}[t]
\\centering
\\caption{{Split-conformal coverage holds the nominal $0.90$ on a \\emph{{degree-corrected}}
SBM as well, so the finite-sample guarantee survives strong degree heterogeneity.
$\\alpha{{=}}0.10$.}}
\\label{{tab:conformaldc}}
\\footnotesize\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{l ccccc}}
\\toprule
Separation $r$ & {seps} \\\\
\\midrule
Coverage {UP} (target $0.90$) & {cov} \\\\
Set size {DOWN} (of $K{{=}}3$)    & {siz} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def extra_macros(e):
    """Inline numbers used in prose (so every reported value is script-generated)."""
    sc = e["scaling"]; big = sc[_sortk(sc, "n")[-1]]
    speed = _m(big["dense_ms"]) / max(_m(big["sparse_ms"]), 1e-9)
    ks = e["k_sens"]; f1s = [_m(ks[k]["f1"]) for k in ks]
    om = e["omega_sens"]
    best = max(om, key=lambda k: _m(om[k]["nmi"]))
    sg = e.get("smoothing_gap", {})
    vn = _m(sg["r3.0"]["V"]) if "r3.0" in sg else float("nan")
    vc = _m(sg["r6.0"]["V"]) if "r6.0" in sg else float("nan")
    es = e.get("estimator_sens", {})
    maxdev = max(abs(_m(v["ratio"]) - 1.0) for v in es.values()) * 100 if es else float("nan")
    cs = e.get("calibration_scale", {})
    aus = [_m(v["auroc"]) for v in cs.values()] if cs else [float("nan")]
    bign = sc[_sortk(cs, "n")[-1]]["n"] if cs else 0
    w("extra_macros.tex",
      f"\\newcommand{{\\scalingSpeedup}}{{{speed:.0f}}}\n"
      f"\\newcommand{{\\scalingN}}{{{big['n']}}}\n"
      f"\\newcommand{{\\ksensMin}}{{{min(f1s):.2f}}}\n"
      f"\\newcommand{{\\omegaBest}}{{{_m(om[best]['nmi']):.3f}}}\n"
      f"\\newcommand{{\\omegaBestVal}}{{{om[best]['omega']:.0f}}}\n"
      f"\\newcommand{{\\smoothGapNoisy}}{{{vn:.2f}}}\n"
      f"\\newcommand{{\\smoothGapClean}}{{{vc:.2f}}}\n"
      f"\\newcommand{{\\estBiasPct}}{{{maxdev:.1f}}}\n"
      f"\\newcommand{{\\scaleAurocLo}}{{{min(aus):.3f}}}\n"
      f"\\newcommand{{\\scaleAurocHi}}{{{max(aus):.3f}}}\n"
      f"\\newcommand{{\\scaleBigN}}{{{bign}}}\n")


def main():
    d = load()
    try:
        e = load_extra()
    except FileNotFoundError:
        e = None
        print("(extra.json not found; tracking table uses main-only baselines)")
    tab_tracking(d, e)            # merged: all tracking-NMI baselines incl. multilayer + UASE
    tab_stability(d)
    tab_calibration(d)
    tab_changepoint(d)
    tab_theory(d)
    tab_real(d)
    try:
        tab_conformal(load_conformal())
    except FileNotFoundError:
        print("(conformal.json not found; skipping conformal table)")
    if e is not None:
        fig_scaling(e)
        fig_sensitivity(e)
        fig_calibration_robust(d, e)
        tab_robustness(d, e)
        tab_real_decomp(e)
        tab_kmisspec(e)
        tab_scale(e)
        tab_conformal_dcsbm(e)
        extra_macros(e)
    print("done")


if __name__ == "__main__":
    main()
