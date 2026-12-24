"""
crm_rev2.py - analyses asked for in the RSC Advances review (December 2026).

Every function reads the main table `master` built in section 4 of the notebook.
Nothing here changes earlier results; all outputs are new files whose names start with N.

N1  chemistry inside the metal-only types (borides, carbides, silicides, pnictides, metals only)
N2  finer compound types: number of elements x anion family / metal-only sub-type
N3  equal weight for each substitution family; gap without the largest families;
    how many lanthanide variants each composition template has
N4  lower-risk alternatives that fall below the high-risk threshold (EU atom share < 0.5);
    which cathode chemistries keep an alternative under the strict rule
N5  stability margin against the MP hull and r2SCAN instability, on the same compounds
N6  a simple screening example: pass / hold / supply-flag lanes for GNoME and the shortlists
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

import crm_audit as ca
import crm_rev as rv

REE = set(ca.REE)
F4 = set(ca.F_IN_CORE)
METRICS = ["has_ree", "has_f_in_core", "has_pgm", "crm_eu_atom"]
HIGH_RISK = 0.5

# --------------------------------------------------------------------------------------
# chemistry labels
# --------------------------------------------------------------------------------------
METALLOID_CLASSES = [("boride", {"B"}), ("carbide", {"C"}), ("silicide", {"Si"}),
                     ("germanide", {"Ge"}), ("pnictide", {"P", "As", "Sb"})]


def metal_only_subtype(elements_str):
    s = set(elements_str.split(","))
    hits = [name for name, els in METALLOID_CLASSES if s & els]
    if not hits:
        return "metals only"
    return hits[0] if len(hits) == 1 else "mixed metalloid"


def anion_subtype(elements_str):
    s = set(elements_str.split(","))
    fam = []
    if "O" in s: fam.append("oxide")
    if s & {"S", "Se", "Te"}: fam.append("chalcogenide")
    if "N" in s: fam.append("nitride")
    if s & {"F", "Cl", "Br", "I"}: fam.append("halide")
    if "H" in s: fam.append("hydride")
    if not fam:
        return "other"
    return fam[0] if len(fam) == 1 else "mixed anion"


def add_fine_types(master):
    """Adds chem_sub (anion family or metal-only sub-type) and s_fine (n elements x chem_sub)."""
    m = master.copy()
    u = pd.Series(m["elements"].unique())
    is_anion = m["chem_class"].eq("anion")
    sub_a = dict(zip(u, u.map(anion_subtype)))
    sub_m = dict(zip(u, u.map(metal_only_subtype)))
    m["chem_sub"] = np.where(is_anion, m["elements"].map(sub_a), m["elements"].map(sub_m))
    m["s_fine"] = m["nelements"].clip(upper=5).astype(str) + "_" + m["chem_class"] + "_" + m["chem_sub"]
    return m


# --------------------------------------------------------------------------------------
# N1  inside the metal-only types
# --------------------------------------------------------------------------------------
def metal_only_breakdown(mf, n_list=(2, 3, 4, 5), ref="MP_known", target="GNoME"):
    """For each metal-only type: sub-type counts, shares of compounds with each element family,
    and how much of the type's rare-earth (and other) gap comes from each sub-type."""
    rows = []
    for n in n_list:
        st = f"{n}_intermetallic"
        d = mf[(mf["s_n5_class"] == st) & mf["group"].isin([target, ref])]
        if not len(d):
            continue
        T, R = d[d.group == target], d[d.group == ref]
        wT = T["chem_sub"].value_counts(normalize=True); wR = R["chem_sub"].value_counts(normalize=True)
        for m in METRICS:
            mT, mR = T.groupby("chem_sub")[m].mean(), R.groupby("chem_sub")[m].mean()
            gap = float(T[m].mean() - R[m].mean())
            for sub in sorted(set(T["chem_sub"]) | set(R["chem_sub"])):
                wt, wr = wT.get(sub, 0.0), wR.get(sub, 0.0)
                a, b = mT.get(sub, np.nan), mR.get(sub, np.nan)
                within = wt * (a - b) if not (np.isnan(a) or np.isnan(b)) else np.nan
                rows.append(dict(type=st, metric=m, sub_type=sub,
                                 n_target=int((T.chem_sub == sub).sum()), n_ref=int((R.chem_sub == sub).sum()),
                                 share_of_target=wt, share_of_ref=wr, mean_target=a, mean_ref=b,
                                 type_gap=gap, within_part=within,
                                 within_part_share_of_type_gap=within / gap if gap else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N2  finer compound types
# --------------------------------------------------------------------------------------
def fine_type_gaps(mf, ref="MP_known", target="GNoME", cutoffs=(100, 50)):
    n_all = int((mf["group"] == target).sum())
    rows = []
    for strata, label in (("s_n5_class", "main types (n elements x anion/metal-only)"),
                          ("s_fine", "finer types (n elements x anion family / metal-only sub-type)")):
        for c in cutoffs:
            ok = rv.support_types(mf, ref, c, strata)
            T = mf[(mf.group == target) & mf[strata].isin(ok)]
            R = mf[(mf.group == ref) & mf[strata].isin(ok)]
            for m in METRICS + [x for x in ("hhi_new", "conc_frac", "china_frac") if x in mf.columns and mf[x].notna().any()]:
                r = rv.matched_gap(T, R, m, strata)
                if r:
                    rows.append(dict(matching=label, min_known_per_type=c, n_types=len(ok),
                                     coverage=len(T) / n_all, **r))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N3  equal weight per substitution family
# --------------------------------------------------------------------------------------
def _weighted_gap_boot(d, metric, strata, wcol, clcol, target, ref, n_boot, seed):
    """Matched gap where each row carries a weight (wcol); the bootstrap draws one Poisson
    weight per cluster (clcol), so whole families move together."""
    rng = np.random.default_rng(seed)
    d = d.dropna(subset=[metric])
    stypes = sorted(set(d[strata])); K = len(stypes)
    pack = {}
    for g in (target, ref):
        x = d[d.group == g]
        s = pd.Categorical(x[strata], categories=stypes).codes
        cl, _ = pd.factorize(x[clcol])
        pack[g] = (s, cl, x[wcol].values.astype(float), x[metric].values.astype(float), cl.max() + 1)

    def stat(bT, bR):
        sT, clT, wT, vT, _ = pack[target]; sR, clR, wR, vR, _ = pack[ref]
        ww_T = wT * bT[clT]; ww_R = wR * bR[clR]
        nT = np.bincount(sT, ww_T, K); mT = np.bincount(sT, ww_T * vT, K)
        nR = np.bincount(sR, ww_R, K); mR = np.bincount(sR, ww_R * vR, K)
        cT = np.bincount(sT, bT[clT], K)                  # type mix from plain counts (not family weights)
        ok = (nT > 0) & (nR > 0) & (cT > 0)
        pi = cT[ok] / cT[ok].sum()
        return float((pi * mT[ok] / nT[ok]).sum() - (pi * mR[ok] / nR[ok]).sum()), \
            float((pi * mT[ok] / nT[ok]).sum()), float((pi * mR[ok] / nR[ok]).sum())
    pt = stat(np.ones(pack[target][4]), np.ones(pack[ref][4]))
    bs = np.array([stat(rng.poisson(1.0, pack[target][4]).astype(float),
                        rng.poisson(1.0, pack[ref][4]).astype(float))[0] for _ in range(n_boot)])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(metric=metric, target=pt[1], ref_matched=pt[2], diff=pt[0], ci_low=lo, ci_high=hi)


def family_weighting(mk, ref="MP_known", target="GNoME", min_ref=100, strata="s_n5_class",
                     n_boot=1000, seed=0, drop_top=(10, 100, 1000)):
    """mk = master with cluster keys (rv.add_cluster_keys). Three views of the same gap:
    (a) every compound counts once (as in the paper), (b) every substitution family counts once
    in both groups, (c) the largest GNoME families removed."""
    ok = rv.support_types(mk, ref, min_ref, strata)
    d = mk[mk.group.isin([target, ref]) & mk[strata].isin(ok)].copy()
    rows = []
    for key, keylab in (("_ln_key", "Ln template (rare earths swapped)"),
                        ("_fam_key", "element family (Ln and Pt-group swapped, stoichiometry ignored)")):
        size = d.groupby(["group", key])[key].transform("size")
        d["_w_one"] = 1.0
        d["_w_fam"] = 1.0 / size
        for m in METRICS:
            for wcol, wlab in (("_w_one", "each compound once (paper)"), ("_w_fam", "each family once")):
                r = _weighted_gap_boot(d, m, strata, wcol, key, target, ref, n_boot, seed)
                rows.append(dict(family_key=keylab, weighting=wlab, **r))
        # largest GNoME families removed
        fam_size_T = d[d.group == target][key].value_counts()
        for k in drop_top:
            big = set(fam_size_T.index[:k])
            dd = d[~((d.group == target) & d[key].isin(big))]
            for m in METRICS:
                r = _weighted_gap_boot(dd, m, strata, "_w_one", key, target, ref, max(n_boot // 5, 100), seed)
                rows.append(dict(family_key=keylab, weighting=f"largest {k} GNoME families removed "
                                 f"({int(fam_size_T.iloc[:k].sum())} compounds)", **r))
    return pd.DataFrame(rows)


def lanthanide_fill(mk, groups=("GNoME", "MP_known", "MP_theoretical")):
    """For composition templates with one rare-earth site: how many different rare earths fill
    the site, and how many GNoME rare-earth compounds share a template with a known material."""
    d = mk[mk.has_ree & mk.group.isin(groups)].copy()
    n_re = d["elements"].map(lambda s: sum(e in REE for e in s.split(",")))
    d = d[n_re == 1]
    d["_re"] = d["elements"].map(lambda s: next(e for e in s.split(",") if e in REE))
    known_t = set(mk.loc[mk.group == "MP_known", "_ln_key"])
    comp_t = set(mk.loc[mk.group.isin(["MP_known", "MP_theoretical"]), "_ln_key"])
    rows = []
    for g in groups:
        x = d[d.group == g]
        if not len(x):
            continue
        fill = x.groupby("_ln_key")["_re"].nunique()
        heavy = set(["Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"])
        rows.append(dict(group=g, one_site_ree_compounds=len(x), templates=len(fill),
                         mean_rare_earths_per_template=fill.mean(),
                         share_templates_10plus=(fill >= 10).mean(),
                         share_compounds_in_10plus_templates=x["_ln_key"].map(fill).ge(10).mean(),
                         share_heavy_lanthanide=x["_re"].isin(heavy).mean(),
                         share_frozen_4f=x["_re"].isin(F4).mean(),
                         share_template_in_known=x["_ln_key"].isin(known_t).mean(),
                         share_template_in_mp=x["_ln_key"].isin(comp_t).mean()))
    # templates present in both GNoME and known: fill in each
    tG = d[d.group == "GNoME"].groupby("_ln_key")["_re"].nunique()
    tK = d[d.group == "MP_known"].groupby("_ln_key")["_re"].nunique()
    both = tG.index.intersection(tK.index)
    if len(both):
        rows.append(dict(group="templates in both GNoME and known", templates=len(both),
                         mean_rare_earths_per_template=float(tG.loc[both].mean()),
                         mean_rare_earths_per_template_known=float(tK.loc[both].mean())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N4  alternatives below the high-risk threshold; cathode chemistries
# --------------------------------------------------------------------------------------
def _type_label(d):
    anion = d["elements"].str.split(",").apply(lambda e: bool(set(e) & {"O", "S", "Se", "Te", "N", "F", "Cl", "Br", "I", "H"}))
    return (d["nelements"].astype(int).clip(upper=5).astype(str) + np.where(anion, "_anion", "_metal")).values


def cathode_chemistry(elements_str):
    s = set(elements_str.split(","))
    if "O" in s:
        for lab, x in (("phosphate", "P"), ("sulfate", "S"), ("silicate", "Si"), ("borate", "B")):
            if x in s:
                return lab
        return "fluoride-oxide" if "F" in s else "oxide"
    if "F" in s: return "fluoride"
    if s & {"S", "Se", "Te"}: return "chalcogenide"
    if s & {"Cl", "Br", "I"}: return "other halide"
    if "N" in s: return "nitride"
    return "other"


def alternatives_below(egj, app_perf, perf_fn, conf_col, risk="crm_eu_atom", high_risk=HIGH_RISK,
                       rel_tol=0.10, abs_tol=0.10, min_risk_drop=0.2, conf_min=0.5, trim_top=0.01,
                       same_type=False):
    """Eqn 14 of the paper, plus the alternative itself must be below the high-risk threshold.
    Returns a summary per shortlist and one row per high-risk candidate."""
    rows, per = [], []
    for (app, sub), d in egj.groupby(["application", "subset"]):
        if app not in app_perf:
            continue
        d = d.copy(); d["perf"] = perf_fn(d, app)
        if conf_col in d.columns:
            d = d[pd.to_numeric(d[conf_col], errors="coerce") >= conf_min]
        d = d.dropna(subset=["perf", risk]).drop_duplicates("gnome_id")
        if len(d) < 30:
            continue
        d = d[d["perf"] <= d["perf"].quantile(1 - trim_top)]
        typ = _type_label(d); mode = app_perf[app][1]
        p, r = d["perf"].values.astype(float), d[risk].values.astype(float)
        tol = rel_tol * np.abs(p) if mode == "higher" else np.full(len(p), abs_tol)
        hr = r >= high_risk
        n_drop, n_below = np.zeros(len(p), int), np.zeros(len(p), int)
        for i in np.where(hr)[0]:
            m = (np.abs(p - p[i]) <= tol[i]) & (r <= r[i] - min_risk_drop)
            if same_type:
                m &= typ == typ[i]
            n_drop[i] = int(m.sum()); n_below[i] = int((m & (r < high_risk)).sum())
        rows.append(dict(application=app, subset=sub, n=len(d), high_risk_n=int(hr.sum()),
                         share_alt_risk_drop=(n_drop[hr] >= 1).mean() if hr.any() else np.nan,
                         share_alt_below_threshold=(n_below[hr] >= 1).mean() if hr.any() else np.nan,
                         median_alts_below=float(np.median(n_below[hr])) if hr.any() else np.nan,
                         conf_min=conf_min, same_type=same_type, tolerance=rel_tol))
        if app == "cathode":
            x = d[hr].assign(n_alt_below=n_below[hr], n_alt_drop=n_drop[hr])
            x["chemistry"] = x["elements"].map(cathode_chemistry)
            per.append(x[["application", "subset", "gnome_id", "formula", "elements", "chemistry",
                          risk, "perf", "n_alt_drop", "n_alt_below"]].assign(conf_min=conf_min, same_type=same_type, tolerance=rel_tol))
    return pd.DataFrame(rows), (pd.concat(per, ignore_index=True) if per else pd.DataFrame())


def cathode_chemistry_table(per):
    if not len(per):
        return pd.DataFrame()
    g = per.groupby(["conf_min", "same_type", "tolerance", "subset", "chemistry"])
    t = g.agg(high_risk_n=("gnome_id", "size"),
              with_alt_below=("n_alt_below", lambda x: int((x >= 1).sum()))).reset_index()
    t["share_with_alt_below"] = t["with_alt_below"] / t["high_risk_n"]
    tot = per.groupby(["conf_min", "same_type", "tolerance", "chemistry"]).agg(
        high_risk_n=("gnome_id", "size"), with_alt_below=("n_alt_below", lambda x: int((x >= 1).sum()))).reset_index()
    tot["subset"] = "all ions"; tot["share_with_alt_below"] = tot["with_alt_below"] / tot["high_risk_n"]
    return pd.concat([t, tot], ignore_index=True)


# --------------------------------------------------------------------------------------
# N5  MP-hull margin and r2SCAN instability on the same compounds
# --------------------------------------------------------------------------------------
def r2scan_vs_mp(r2j, margin_col="e_decomp_mp", flags=("has_f_in_core", "has_ree")):
    """r2j = join of GNoME and DeepMind's r2SCAN file (from v2.r2scan_check), column e_r2 (eV/atom)."""
    d = r2j.dropna(subset=[margin_col, "e_r2"]).copy()
    d["mp_margin_meV"] = -1000 * d[margin_col].astype(float)
    d["r2_meV"] = 1000 * d["e_r2"].astype(float)
    d["mp_bin"] = pd.cut(d["mp_margin_meV"], [-np.inf, 10, 25, 50, np.inf], right=False,
                         labels=["<10", "10-25", "25-50", ">=50"]).astype(str)
    rows = []
    for f in flags:
        for val in (True, False):
            s = d[d[f] == val]
            rows.append(dict(flag=f, flag_value=val, mp_bin="all", n=len(s),
                             median_mp_margin_meV=s.mp_margin_meV.median(),
                             share_mp_margin_below_25=(s.mp_margin_meV < 25).mean(),
                             share_r2_above_1meV=(s.r2_meV > 1).mean(),
                             share_r2_above_25meV=(s.r2_meV > 25).mean(),
                             spearman_mp_vs_r2=s[["mp_margin_meV", "r2_meV"]].corr("spearman").iloc[0, 1]))
            for b in ["<10", "10-25", "25-50", ">=50"]:
                sb = s[s.mp_bin == b]
                rows.append(dict(flag=f, flag_value=val, mp_bin=b, n=len(sb),
                                 share_r2_above_1meV=(sb.r2_meV > 1).mean() if len(sb) else np.nan,
                                 share_r2_above_25meV=(sb.r2_meV > 25).mean() if len(sb) else np.nan))
        # odds of r2SCAN instability with the MP margin bin added to the strata
        for strata, lab in (("s_n_class", "type"), ("_s_bin", "type x MP-margin bin")):
            x = d.assign(_s_bin=d["s_n_class"] + "_" + d["mp_bin"], stable_before=True,
                         lost=d["r2_meV"] > 1, group="GNoME")
            o = ca.mantel_haenszel_or(x, f, "GNoME", strata)
            rows.append(dict(flag=f, flag_value="odds_ratio r2SCAN > 1 meV/atom, strata: " + lab, n=len(x),
                             share_r2_above_1meV=o.get("or_mh"), ci_low=o.get("ci_low"), ci_high=o.get("ci_high")))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N6  screening lanes
# --------------------------------------------------------------------------------------
def lanes(df, margin_col="e_decomp_mp", thr_meV=25.0, high_risk=HIGH_RISK, conc_col="conc_frac"):
    """hold   = frozen-4f lanthanide and MP-hull margin below thr (check with a 4f-explicit method first)
       supply = EU atom share >= high_risk, or (if available) at least half the atoms from elements
                where one country produces >= 50%
       pass   = neither"""
    margin = -1000 * df[margin_col].astype(float)
    hold = df["has_f_in_core"].astype(bool) & (margin < thr_meV)
    supply = df["crm_eu_atom"].astype(float) >= high_risk
    if conc_col in df.columns and df[conc_col].notna().any():
        supply |= df[conc_col].astype(float).fillna(0) >= 0.5
    return np.select([hold & supply, hold, supply], ["hold + supply flag", "hold", "supply flag"], "pass")


def lane_table(G, egj=None, app_perf=None, perf_fn=None, conf_col=None, margin_col="e_decomp_mp",
               top_k=(10, 50), conf_min=0.5, trim_top=0.01):
    rows = []
    g = G.dropna(subset=[margin_col]).copy()
    g["lane"] = lanes(g, margin_col)
    for lane, share in g["lane"].value_counts(normalize=True).items():
        rows.append(dict(set="all GNoME", subset="", top_k="all", lane=lane, share=share, n=len(g)))
    if egj is not None and len(egj):
        add = G[["gnome_id", "has_f_in_core", margin_col] + [c for c in ("conc_frac",) if c in G.columns]]
        e = egj.drop(columns=[c for c in add.columns if c != "gnome_id" and c in egj.columns]).merge(add, on="gnome_id", how="left")
        for (app, sub), d in e.groupby(["application", "subset"]):
            if app not in app_perf:
                continue
            d = d.copy(); d["perf"] = perf_fn(d, app)
            if conf_col in d.columns:
                d = d[pd.to_numeric(d[conf_col], errors="coerce") >= conf_min]
            d = d.dropna(subset=["perf", margin_col]).drop_duplicates("gnome_id")
            if len(d) < 30:
                continue
            d = d[d["perf"] <= d["perf"].quantile(1 - trim_top)]
            d["lane"] = lanes(d, margin_col)
            d = d.sort_values("perf", ascending=False)
            for k in ("all",) + tuple(top_k):
                x = d if k == "all" else d.head(k)
                for lane, share in x["lane"].value_counts(normalize=True).items():
                    rows.append(dict(set=app, subset=sub, top_k=k, lane=lane, share=share, n=len(x)))
            # cost of keeping only the pass lane: mean performance of the top 10
            allp = d.head(10)["perf"].mean(); passp = d[d.lane == "pass"].head(10)["perf"].mean()
            rows.append(dict(set=app, subset=sub, top_k=10, lane="top-10 mean performance: all / pass lane only",
                             share=np.nan, n=len(d), perf_all=allp, perf_pass=passp,
                             n_pass=int((d.lane == "pass").sum())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N7  lanthanide controls: Y and Sc (no 4f), La/Ce/Eu/Gd (4f in valence), frozen-4f lanthanides
# --------------------------------------------------------------------------------------
NO_4F = ["Sc", "Y"]
F4_VALENCE = ["La", "Ce", "Eu", "Gd"]


def re_class(e):
    return "frozen-4f" if e in F4 else ("4f in valence" if e in F4_VALENCE else ("no 4f (Sc, Y)" if e in NO_4F else "other"))


def lanthanide_controls(mk, ratios=None, margin_col="e_decomp_mp", ref="MP_known", target="GNoME"):
    """One row per rare earth: counts, type-matched ratio (if given), share of one-site templates
    that contain it, and the MP-hull margin of single-rare-earth GNoME compounds."""
    d = mk[mk.group.isin([target, ref]) & mk.has_ree].copy()
    n_re = d["elements"].map(lambda s: sum(e in REE for e in s.split(",")))
    one = d[n_re == 1].copy()
    one["_re"] = one["elements"].map(lambda s: next(e for e in s.split(",") if e in REE))
    rows = []
    tmpl = {g: one[one.group == g].groupby("_ln_key")["_re"].apply(set) for g in (target, ref)}
    for e in sorted(REE, key=lambda x: ca.LANTHANIDES.index(x) if x in ca.LANTHANIDES else -1):
        r = dict(element=e, re_class=re_class(e),
                 n_target=int(d[d.group == target]["elements"].str.split(",").map(lambda x: e in x).sum()),
                 n_ref=int(d[d.group == ref]["elements"].str.split(",").map(lambda x: e in x).sum()))
        for g, lab in ((target, "target"), (ref, "ref")):
            t = tmpl[g]
            r[f"share_templates_with_{lab}"] = float(t.map(lambda x: e in x).mean()) if len(t) else np.nan
        g1 = one[(one.group == target) & (one._re == e)]
        if margin_col in g1.columns and len(g1):
            m = -1000 * g1[margin_col].astype(float)
            r["median_mp_margin_meV_target"] = float(m.median())
            r["share_margin_below_25_target"] = float((m < 25).mean())
        if ratios is not None and e in set(ratios["element"]):
            rr = ratios.set_index("element").loc[e]
            r.update(ratio_type_matched=float(rr["ratio"]), ratio_ci_low=float(rr["ratio_ci_low"]), ratio_ci_high=float(rr["ratio_ci_high"]))
        rows.append(r)
    out = pd.DataFrame(rows)
    # pairs that differ only in the 4f treatment: in templates that hold one of the pair, how often the other
    pairs = [("Tb", "Gd"), ("Ho", "Y"), ("Dy", "Y"), ("Er", "Y"), ("Nd", "La"), ("Sm", "Gd"), ("Lu", "Y")]
    prow = []
    for a, b in pairs:
        for g, lab in ((target, "GNoME"), (ref, "known")):
            t = tmpl[g]
            if not len(t):
                continue
            ha, hb = t.map(lambda x: a in x), t.map(lambda x: b in x)
            prow.append(dict(pair=f"{a} vs {b}", group=lab, templates_with_either=int((ha | hb).sum()),
                             only_a=int((ha & ~hb).sum()), only_b=int((hb & ~ha).sum()), both=int((ha & hb).sum())))
    return out, pd.DataFrame(prow)


# --------------------------------------------------------------------------------------
# N8  reference restricted to known materials on or near the MP hull
# --------------------------------------------------------------------------------------
def stable_reference(mf, cutoffs_eV=(0.0, 0.025, 0.1), min_ref=100, target="GNoME",
                     refs=("MP_known", "MP_theoretical"), strata="s_n5_class"):
    n_all = int((mf.group == target).sum())
    rows = []
    for ref in refs:
        base = mf[mf.group == ref]
        for c in (None,) + tuple(cutoffs_eV):
            R = base if c is None else base[base["e_hull_mp"].astype(float) <= c + 1e-9]
            tmp = pd.concat([mf[mf.group == target], R])
            ok = rv.support_types(tmp, ref, min_ref, strata)
            T = mf[(mf.group == target) & mf[strata].isin(ok)]
            RR = R[R[strata].isin(ok)]
            for m in METRICS:
                r = rv.matched_gap(T, RR, m, strata)
                if r:
                    rows.append(dict(ref=ref, e_hull_max_eV="all" if c is None else c, n_ref_kept=len(R),
                                     n_types=len(ok), coverage=len(T) / n_all, **r))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N9  ordered versions of one disordered phase counted once
# --------------------------------------------------------------------------------------
def merged_key(comp_str):
    """All rare-earth sites merged: LaCeNi4 and LaNi2 both become Ln0.333 Ni0.667."""
    c = ca.parse_composition(comp_str)
    tot = sum(c.values()); ln = sum(v for e, v in c.items() if e in REE)
    parts = {e: v for e, v in c.items() if e not in REE}
    if ln:
        parts["Ln"] = ln
    return ";".join(f"{e}:{v / tot:.3f}" for e, v in sorted(parts.items()))


def disorder_merge(mf, ref="MP_known", target="GNoME", min_ref=100, strata="s_n5_class"):
    d = mf[mf.group.isin([target, ref])].copy()
    comp = pd.Series(d["composition"].unique())
    d["_mkey"] = d["composition"].map(dict(zip(comp, comp.map(merged_key))))
    # one entry per merged composition and group; flags = any member has it (a disordered phase
    # with any rare earth on the site still contains a rare earth)
    agg = {m: "max" for m in ("has_ree", "has_f_in_core", "has_pgm")}
    agg.update({"crm_eu_atom": "mean", strata: "first", "elements": "first"})
    u = d.groupby(["group", "_mkey"]).agg(agg).reset_index()
    for m in ("has_ree", "has_f_in_core", "has_pgm"):
        u[m] = u[m].astype(bool)
    ok = rv.support_types(u, ref, min_ref, strata)
    rows = []
    for lab, src in (("every entry (paper)", d), ("one entry per merged composition", u)):
        T = src[(src.group == target) & src[strata].isin(ok)]; R = src[(src.group == ref) & src[strata].isin(ok)]
        for m in METRICS:
            r = rv.matched_gap(T, R, m, strata)
            if r:
                rows.append(dict(counting=lab, n_target_total=int((src.group == target).sum()),
                                 n_ref_total=int((src.group == ref).sum()), **r))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N4b other risk measures for the alternatives test
# --------------------------------------------------------------------------------------
def add_alt_risk(egj):
    """eu_wo_ion: EU atom share among atoms other than the working ion (cathodes);
    ree_pgm_atom: share of atoms that are rare earths or Pt-group metals."""
    e = egj.copy()
    from pymatgen.core import Composition
    PG = set(rv.PGM); EU = set(ca.CRM_EU2023)
    def f(row):
        try:
            c = {str(k): float(v) for k, v in Composition(str(row["formula"])).get_el_amt_dict().items()}
        except Exception:
            c = {}
        tot = sum(c.values()) or np.nan
        rp = sum(v for el, v in c.items() if el in REE or el in PG) / tot
        ion = row["subset"] if row["application"] == "cathode" else None
        rest = {el: v for el, v in c.items() if el != ion}
        tr = sum(rest.values()) or np.nan
        eu = sum(v for el, v in rest.items() if el in EU) / tr
        return pd.Series({"ree_pgm_atom": rp, "eu_wo_ion": eu})
    e[["ree_pgm_atom", "eu_wo_ion"]] = e.apply(f, axis=1)
    return e


# --------------------------------------------------------------------------------------
# N10  real chemical systems (exact element set) counted once; N11 Pt-group-only template
# --------------------------------------------------------------------------------------
def pgm_key(comp_str):
    """Template with only the Pt-group metals swapped (stoichiometry kept)."""
    c = ca.parse_composition(comp_str)
    return ";".join(sorted(f"{'Pg' if e in rv.PGM else e}:{v:g}" for e, v in c.items()))


def system_and_pgm_weighting(mk, ref="MP_known", target="GNoME", min_ref=100, strata="s_n5_class", n_boot=1000, seed=0):
    ok = rv.support_types(mk, ref, min_ref, strata)
    d = mk[mk.group.isin([target, ref]) & mk[strata].isin(ok)].copy()
    els = pd.Series(d["elements"].unique())
    d["_sys_key"] = d["elements"].map(dict(zip(els, els.map(lambda s: ",".join(sorted(s.split(",")))))))
    comp = pd.Series(d["composition"].unique())
    d["_pgm_key"] = d["composition"].map(dict(zip(comp, comp.map(pgm_key))))
    rows = []
    for key, lab in (("_sys_key", "real chemical system (exact element set)"), ("_pgm_key", "Pt-group template (Pt-group metals swapped)"),
                     ("_fam_key", "skeleton (rare earths and Pt-group metals each one symbol)")):
        d["_w"] = 1.0 / d.groupby(["group", key])[key].transform("size")
        for m in METRICS:
            r = _weighted_gap_boot(d, m, strata, "_w", key, target, ref, n_boot, seed)
            rows.append(dict(family_key=lab, weighting="each family once", n_families_target=int(d[d.group == target][key].nunique()),
                             n_families_ref=int(d[d.group == ref][key].nunique()), **r))
    # how many real rare-earth systems per rare-earth skeleton, and how many different rare earths per skeleton
    re_d = d[d.has_ree]
    sk = re_d.groupby(["group", "_fam_key"]).agg(systems=("_sys_key", "nunique"), compounds=("_sys_key", "size"))
    sk_stats = sk.groupby("group").agg(skeletons=("systems", "size"), mean_systems=("systems", "mean"),
                                       mean_compounds=("compounds", "mean")).reset_index()
    return pd.DataFrame(rows), sk_stats


# --------------------------------------------------------------------------------------
# N12  compounds with two or more different rare earths
# --------------------------------------------------------------------------------------
def multi_re(mf, ref="MP_known", target="GNoME", min_ref=100, strata="s_n5_class"):
    d = mf.copy()
    d.loc[d.group.str.startswith("EXT_"), "group"] = "other databases (all)"
    d["n_re"] = d["elements"].map(lambda s: sum(e in REE for e in s.split(",")))
    rows = []
    for g, x in d[d.has_ree].groupby("group"):
        vc = x["n_re"].value_counts(normalize=True)
        rows.append(dict(view="share of rare-earth compounds", group=g, n_re_compounds=len(x),
                         share_1=vc.get(1, 0.0), share_2=vc.get(2, 0.0), share_3plus=float(vc[vc.index >= 3].sum())))
    ok = rv.support_types(d, ref, min_ref, strata)
    dd = d[d[strata].isin(ok) & d.has_ree].assign(multi=lambda x: (x.n_re >= 2).astype(float))
    r = rv.matched_gap(dd[dd.group == target], dd[dd.group == ref], "multi", strata)
    if r:
        rows.append(dict(view="matched share with >=2 rare earths (common support)", group=target, **r))
    for sub, x in d[(d.group == target) & (d.s_n5_class == "4_intermetallic") & d.has_ree].groupby("chem_sub"):
        rows.append(dict(view="GNoME 4-element metal-only, share with >=2 rare earths", group=sub, n_re_compounds=len(x),
                         share_2=float((x.n_re >= 2).mean())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N14  twins: the same composition template with two different rare earths
# --------------------------------------------------------------------------------------
TWIN_PAIRS = [("Gd", "Tb"), ("Gd", "Dy"), ("Eu", "Sm"), ("La", "Pr"), ("Ce", "Pr"), ("Y", "Ho"), ("Y", "Dy"), ("Gd", "Y")]


def twins(mk, margin_col="e_decomp_mp"):
    """For one-rare-earth templates that exist with both elements of a pair: compare energies.
    MP entries: energy above the MP hull (e_hull_mp, eV/atom). GNoME entries: MP-hull margin."""
    from scipy.stats import wilcoxon
    d = mk[mk.has_ree].copy()
    n_re = d["elements"].map(lambda s: sum(e in REE for e in s.split(",")))
    d = d[n_re == 1].copy()
    d["_re"] = d["elements"].map(lambda s: next(e for e in s.split(",") if e in REE))
    rows = []
    sets = {"MP (known + computed), energy above hull": (d[d.group.isin(["MP_known", "MP_theoretical"])], "e_hull_mp", 1000.0),
            "GNoME, distance below MP hull": (d[d.group == "GNoME"], margin_col, -1000.0)}
    for lab, (x, col, sc) in sets.items():
        if col not in x.columns:
            continue
        pv = x.assign(_v=x[col].astype(float) * sc).pivot_table(index="_ln_key", columns="_re", values="_v", aggfunc="min")
        for a, b in TWIN_PAIRS:
            if a in pv.columns and b in pv.columns:
                both = pv[[a, b]].dropna()
                if len(both) >= 5:
                    diff = both[a] - both[b]
                    p = wilcoxon(both[a], both[b]).pvalue if (diff != 0).any() else np.nan
                    rows.append(dict(set=lab, pair=f"{a} vs {b}", n_twins=len(both), median_a=float(both[a].median()),
                                     median_b=float(both[b].median()), median_diff_meV=float(diff.median()),
                                     share_a_higher=float((diff > 0).mean()), wilcoxon_p=p))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N15  the same element ratios for the other computed databases
# --------------------------------------------------------------------------------------
def ratios_for_group(mf, group, n_boot=200, seed=0):
    """group: a group name, or 'EXT' for all other computed databases together."""
    m = mf[mf.group.str.startswith("EXT_") | (mf.group == "MP_known")].copy() if group == "EXT" else mf[mf.group.isin([group, "MP_known"])].copy()
    m.loc[m.group != "MP_known", "group"] = "GNoME"
    r = rv.element_ratios_type_matched(m, n_boot=n_boot, seed=seed)
    return r.assign(target_group="other databases (all)" if group == "EXT" else group)


# --------------------------------------------------------------------------------------
# N13  rare-earth ratios against ionic radius and 4f treatment
# --------------------------------------------------------------------------------------
SHANNON_CN8_3PLUS = {"Sc": 0.870, "Y": 1.019, "La": 1.160, "Ce": 1.143, "Pr": 1.126, "Nd": 1.109, "Sm": 1.079, "Eu": 1.066,
                     "Gd": 1.053, "Tb": 1.040, "Dy": 1.027, "Ho": 1.015, "Er": 1.004, "Tm": 0.994, "Lu": 0.977}  # Shannon 1976, Angstrom


def radius_regression(n7):
    import statsmodels.api as sm
    x = n7[n7.element.isin(SHANNON_CN8_3PLUS)].copy()
    x["log2r"] = np.log2(x.ratio_type_matched); x["rad"] = x.element.map(SHANNON_CN8_3PLUS)
    x["val4f"] = (x.re_class == "4f in valence").astype(float); x["no4f"] = x.re_class.str.startswith("no 4f").astype(float)
    rows = []
    for lab, d in (("all 15", x), ("without Sc", x[x.element != "Sc"])):
        for cols in (["rad"], ["rad", "val4f"], ["rad", "val4f", "no4f"]):
            m = sm.OLS(d.log2r, sm.add_constant(d[cols])).fit(); ci = m.conf_int()
            for c in cols:
                rows.append(dict(sample=lab, model="+".join(cols), term=c, coef=m.params[c], se=m.bse[c], p=m.pvalues[c],
                                 ci_low=ci.loc[c, 0], ci_high=ci.loc[c, 1], r2=m.rsquared, n=len(d)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N16  calibrated screening lanes: thresholds set against known materials
# --------------------------------------------------------------------------------------
def lanes_variant(df, margin_col, hold_meV, flag_rule, k_cut=None):
    margin = -1000 * df[margin_col].astype(float) if margin_col in df.columns else pd.Series(np.nan, index=df.index)
    hold = df["has_f_in_core"].astype(bool) & (margin < hold_meV)
    eu = df["crm_eu_atom"].astype(float); k = df["conc_frac"].astype(float).fillna(0) if "conc_frac" in df.columns else eu * 0
    if flag_rule == "standard":
        flag = (eu >= HIGH_RISK) | (k >= 0.5)
    elif flag_rule == "both":
        flag = (eu >= HIGH_RISK) & (k >= 0.5)
    else:                                   # "known q": compound HHI above a quantile of known materials
        flag = df["hhi_new"].astype(float).fillna(0) > k_cut
    return np.select([hold & flag, hold, flag], ["hold + supply flag", "hold", "supply flag"], "pass")


def calibrated_lanes(master, G, egj=None, app_perf=None, perf_fn=None, conf_col=None, margin_col="e_decomp_mp",
                     conf_min=0.5, trim_top=0.01):
    known = master[master.group == "MP_known"]
    q90 = float(known["hhi_new"].astype(float).dropna().quantile(0.90))
    q75 = float(known["hhi_new"].astype(float).dropna().quantile(0.75))
    variants = [("standard (paper)", 25.0, "standard", None),
                ("strict: margin < 10 meV, EU and K both high", 10.0, "both", None),
                (f"calibrated: margin < 10 meV, HHI above known 90th pct ({q90:.0f})", 10.0, "known q", q90),
                (f"calibrated: margin < 10 meV, HHI above known 75th pct ({q75:.0f})", 10.0, "known q", q75)]
    rows = []
    g = G.dropna(subset=[margin_col])
    for lab, h, rule, kc in variants:
        lane = pd.Series(lanes_variant(g, margin_col, h, rule, kc))
        for l, s in lane.value_counts(normalize=True).items():
            rows.append(dict(variant=lab, set="all GNoME", subset="", lane=l, share=s, n=len(g)))
        kl = pd.Series(lanes_variant(known.assign(has_f_in_core=False), margin_col, h, rule, kc))
        rows.append(dict(variant=lab, set="known materials (flag only)", subset="", lane="supply flag",
                         share=float((kl != "pass").mean()), n=len(known)))
        if egj is None:
            continue
        add = G[["gnome_id", "has_f_in_core", margin_col] + [c for c in ("conc_frac", "hhi_new") if c in G.columns]]
        e = egj.drop(columns=[c for c in add.columns if c != "gnome_id" and c in egj.columns]).merge(add, on="gnome_id", how="left")
        for (app, sub), d in e.groupby(["application", "subset"]):
            if app not in app_perf:
                continue
            d = d.copy(); d["perf"] = perf_fn(d, app)
            if conf_col in d.columns:
                d = d[pd.to_numeric(d[conf_col], errors="coerce") >= conf_min]
            d = d.dropna(subset=["perf", margin_col]).drop_duplicates("gnome_id")
            if len(d) < 30:
                continue
            d = d[d["perf"] <= d["perf"].quantile(1 - trim_top)].sort_values("perf", ascending=False)
            d["lane"] = lanes_variant(d, margin_col, h, rule, kc)
            allp = d.head(10)["perf"].mean(); passp = d[d.lane == "pass"].head(10)["perf"].mean()
            rows.append(dict(variant=lab, set=app, subset=sub, lane="pass share (all) / top-10 mean all / pass only",
                             share=float((d.lane == "pass").mean()), n=len(d), perf_all=allp, perf_pass=passp,
                             share_top10_pass=float((d.head(10).lane == "pass").mean())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N17  supply concentration (HHI) as a ranking weight
# --------------------------------------------------------------------------------------
def hhi_reranking(egj, app_perf, perf_fn, conf_col, lambdas=(0.25, 0.5, 1.0), conf_min=0.5, trim_top=0.01, k=10):
    """score = z(perf) - lambda * z(HHI) within each shortlist; how much the top 10 change."""
    rows = []
    for (app, sub), d in egj.groupby(["application", "subset"]):
        if app not in app_perf:
            continue
        d = d.copy(); d["perf"] = perf_fn(d, app)
        if conf_col in d.columns:
            d = d[pd.to_numeric(d[conf_col], errors="coerce") >= conf_min]
        d = d.dropna(subset=["perf", "hhi_new"]).drop_duplicates("gnome_id")
        if len(d) < 30:
            continue
        d = d[d["perf"] <= d["perf"].quantile(1 - trim_top)]
        zp = (d.perf - d.perf.mean()) / d.perf.std(); zh = (d.hhi_new - d.hhi_new.mean()) / d.hhi_new.std()
        top0 = d.loc[zp.sort_values(ascending=False).index[:k]]
        for lam in lambdas:
            top = d.loc[(zp - lam * zh).sort_values(ascending=False).index[:k]]
            rows.append(dict(application=app, subset=sub, n=len(d), lam=lam,
                             n_changed=int(k - len(set(top.gnome_id) & set(top0.gnome_id))),
                             hhi_top_before=float(top0.hhi_new.mean()), hhi_top_after=float(top.hhi_new.mean()),
                             perf_top_before=float(top0.perf.mean()), perf_top_after=float(top.perf.mean()),
                             eu_top_before=float(top0.crm_eu_atom.mean()), eu_top_after=float(top.crm_eu_atom.mean())))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N18  a structure proxy: compound type x crystal system x formula units per cell (Z)
# --------------------------------------------------------------------------------------
def structure_proxy_gaps(mf, ref="MP_known", target="GNoME", cutoffs=(100, 30)):
    d = mf[mf.group.isin([target, ref])].copy()
    comp = pd.Series(d["composition"].unique())
    fa = dict(zip(comp, comp.map(lambda s: sum(ca.parse_composition(s).values()))))
    z = (pd.to_numeric(d["nsites"], errors="coerce") / d["composition"].map(fa)).round()
    d["Z"] = z.astype("Int64").astype(str)
    cs = d["crystal_system"].astype(str)
    d = d[(cs != "unknown") & (cs != "nan") & (d["Z"] != "<NA>")]
    keys = {"type x crystal system": d["s_n5_class"] + "|" + cs,
            "type x crystal system x Z": d["s_n5_class"] + "|" + cs + "|" + d["Z"]}
    if "spacegroup" in d.columns:
        keys["type x space group"] = d["s_n5_class"] + "|" + d["spacegroup"].astype(str)
    rows = []
    for lab, key in keys.items():
        d["_k"] = key
        for c in cutoffs:
            ok = rv.support_types(d, ref, c, "_k")
            x = d[d["_k"].isin(ok)]
            T, R = x[x.group == target], x[x.group == ref]
            for m in METRICS:
                r = rv.matched_gap(T, R, m, "_k")
                if r:
                    rows.append(dict(strata=lab, min_ref=c, n_types=len(ok), coverage=len(T) / (mf.group == target).sum(), **r))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N19  skeleton overlap with known materials, and the same filling statistics for non-rare-earth skeletons
# --------------------------------------------------------------------------------------
def skeleton_overlap(mk, ref="MP_known", target="GNoME"):
    d = mk[mk.group.isin([target, ref])].copy()
    els = pd.Series(d["elements"].unique())
    d["_sys_key"] = d["elements"].map(dict(zip(els, els.map(lambda s: ",".join(sorted(s.split(",")))))))
    rows = []
    for lab, sub in (("rare-earth skeletons", d[d.has_ree.astype(bool)]), ("skeletons without a rare earth", d[~d.has_ree.astype(bool)])):
        known_sk = set(sub[sub.group == ref]["_fam_key"])
        t = sub[sub.group == target]
        sk = sub.groupby(["group", "_fam_key"]).agg(systems=("_sys_key", "nunique"), compounds=("_sys_key", "size")).reset_index()
        for g in (target, ref):
            x = sk[sk.group == g]
            rows.append(dict(set=lab, group=g, skeletons=len(x), mean_systems=x.systems.mean(), mean_compounds=x.compounds.mean(),
                             median_compounds=x.compounds.median()))
        tsk = set(t["_fam_key"])
        rows.append(dict(set=lab, group="overlap", skeletons=len(tsk & known_sk),
                         share_target_skeletons_in_known=len(tsk & known_sk) / max(len(tsk), 1),
                         share_target_compounds_in_known_skeletons=float(t["_fam_key"].isin(known_sk).mean())))
        # filling in shared skeletons only
        sh = sk[sk._fam_key.isin(tsk & known_sk)]
        for g in (target, ref):
            x = sh[sh.group == g]
            rows.append(dict(set=lab + " (shared only)", group=g, skeletons=len(x), mean_systems=x.systems.mean(), mean_compounds=x.compounds.mean()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N20  near-hull share by rare-earth class (is a thin margin a frozen-4f feature?), and twin selection
# --------------------------------------------------------------------------------------
NO4F = {"Sc", "Y"}; VAL4F = {"La", "Ce", "Eu", "Gd"}


def re_class_of(elements_str):
    r = {e for e in elements_str.split(",") if e in REE}
    if not r:
        return "no rare earth"
    if r <= NO4F:
        return "Y/Sc only"
    if r <= VAL4F:
        return "4f kept only (La, Ce, Eu, Gd)"
    if r <= F4:
        return "frozen-4f only"
    return "mixed classes"


def mh_or(d, flag, outcome, strata):
    R = S = P_R = PS_QR = Q_S = 0.0
    for _, x in d.groupby(strata):
        a = (x[flag] & x[outcome]).sum(); b = (x[flag] & ~x[outcome]).sum()
        c = (~x[flag] & x[outcome]).sum(); dd = (~x[flag] & ~x[outcome]).sum(); n = a + b + c + dd
        if n == 0 or a + b == 0 or c + dd == 0:
            continue
        r, s_ = a * dd / n, b * c / n; p, q = (a + dd) / n, (b + c) / n
        R += r; S += s_; P_R += p * r; PS_QR += p * s_ + q * r; Q_S += q * s_
    if R == 0 or S == 0:
        return np.nan, np.nan, np.nan
    orr = R / S; se = math.sqrt(P_R / (2 * R * R) + PS_QR / (2 * R * S) + Q_S / (2 * S * S))
    return orr, math.exp(math.log(orr) - 1.96 * se), math.exp(math.log(orr) + 1.96 * se)


def stability_by_re_class(mf, margin_col="e_decomp_mp", thr_meV=25.0, strata="s_n5_class"):
    g = mf[(mf.group == "GNoME")].dropna(subset=[margin_col]).copy()
    els = pd.Series(g["elements"].unique())
    g["re_class"] = g["elements"].map(dict(zip(els, els.map(re_class_of))))
    g["margin_meV"] = -1000 * g[margin_col].astype(float)
    g["near"] = g["margin_meV"] < thr_meV
    rows = []
    for cl, x in g.groupby("re_class"):
        row = dict(view="by class", re_class=cl, n=len(x), median_margin_meV=x.margin_meV.median(), share_near=x.near.mean())
        if cl != "no rare earth":
            y = g[g.re_class.isin([cl, "no rare earth"])].copy(); y["flag"] = y.re_class == cl
            row["or_near_vs_no_re"], row["ci_low"], row["ci_high"] = mh_or(y, "flag", "near", strata)
        rows.append(row)
    # each single rare earth: all single-element compounds vs those in a Gd/Tb-type twin
    n_re = g["elements"].map(lambda s: sum(e in REE for e in s.split(",")))
    s1 = g[n_re == 1].copy(); s1["_re"] = s1["elements"].map(lambda s: next(e for e in s.split(",") if e in REE))
    for e, x in s1.groupby("_re"):
        rows.append(dict(view="single rare earth", re_class=e, n=len(x), median_margin_meV=x.margin_meV.median(), share_near=x.near.mean()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N21  space-group matching (when space groups are available for both groups)
# --------------------------------------------------------------------------------------
def attach_spacegroups(mf, graw=None, lake="/root/mp_lake"):
    """Adds 'spacegroup' from the GNoME summary file and from the MP data lake if both can be found."""
    import glob
    out = mf.copy(); out["spacegroup"] = np.nan; note = []
    if graw is not None:
        c = [k for k in graw.columns if "space" in k.lower() and "number" in k.lower()] or [k for k in graw.columns if "space" in k.lower()]
        idc = [k for k in graw.columns if k.lower().replace(" ", "").replace("_", "") == "materialid"]
        if c and idc:
            m = dict(zip(graw[idc[0]].astype(str), graw[c[0]]))
            gi = out.group == "GNoME"
            out.loc[gi, "spacegroup"] = out.loc[gi, "gnome_id"].astype(str).map(m).values
            note.append(f"GNoME space group from column '{c[0]}'")
    files = [f for f in glob.glob(f"{lake}/**/*.parquet", recursive=True) if "summary" in f and "_delta_log" not in f]
    if files:
        import pyarrow.dataset as pads
        t = pads.dataset(files, format="parquet").to_table(columns=["material_id", "symmetry"]).to_pandas()
        t["sg"] = t["symmetry"].map(lambda s: (s or {}).get("number"))
        m = dict(zip(t["material_id"].astype(str), t["sg"]))
        mi = out.group.str.startswith("MP")
        out.loc[mi, "spacegroup"] = out.loc[mi, "material_id"].astype(str).map(m).values
        note.append(f"MP space group from {len(files)} lake files")
    return out, "; ".join(note) or "no space groups found"


# --------------------------------------------------------------------------------------
# N22  disorder merge combined with finer strata and with chemical-system counting; mass share on the common support
# --------------------------------------------------------------------------------------
def disorder_extended(mf, ref="MP_known", target="GNoME"):
    d = mf[mf.group.isin([target, ref])].copy()
    comp = pd.Series(d["composition"].unique())
    d["_mkey"] = d["composition"].map(dict(zip(comp, comp.map(merged_key))))
    fa = dict(zip(comp, comp.map(lambda s: sum(ca.parse_composition(s).values()))))
    d["Z"] = (pd.to_numeric(d["nsites"], errors="coerce") / d["composition"].map(fa)).round().astype("Int64").astype(str)
    d["s_z"] = d["s_n5_class"] + "|" + d["crystal_system"].astype(str) + "|" + d["Z"]
    agg = {m: "max" for m in ("has_ree", "has_f_in_core", "has_pgm")}
    agg.update({"crm_eu_atom": "mean", "s_n5_class": "first", "s_fine": "first", "s_z": "first", "elements": "first"})
    u = d.groupby(["group", "_mkey"]).agg(agg).reset_index()
    for m in ("has_ree", "has_f_in_core", "has_pgm"):
        u[m] = u[m].astype(bool)
    rows = []
    for strata, cut in (("s_n5_class", 100), ("s_fine", 100), ("s_z", 100)):
        ok = rv.support_types(u, ref, cut, strata)
        T = u[(u.group == target) & u[strata].isin(ok)]; R = u[(u.group == ref) & u[strata].isin(ok)]
        for m in METRICS:
            r = rv.matched_gap(T, R, m, strata)
            if r:
                rows.append(dict(check=f"merged sites, matched on {strata}", **r))
    # merged sites + each merged chemical system once (all rare earths -> one symbol already merges systems; use element set of merged key)
    u["_msys"] = u["_mkey"].map(lambda k: ",".join(sorted({p.split(":")[0] for p in k.split(";")})))
    ok = rv.support_types(u, ref, 100, "s_n5_class")
    v = u[u.s_n5_class.isin(ok)].copy()
    v["_w"] = 1.0 / v.groupby(["group", "_msys"])["_msys"].transform("size")
    for m in METRICS:
        r = _weighted_gap_boot(v, m, "s_n5_class", "_w", "_msys", target, ref, 200, 0)
        rows.append(dict(check="merged sites, each merged system once", **r))
    # mass share on the common support
    ok = rv.support_types(d, ref, 100, "s_n5_class")
    T = d[(d.group == target) & d.s_n5_class.isin(ok)]; R = d[(d.group == ref) & d.s_n5_class.isin(ok)]
    for m in ("crm_eu_mass", "crm_us_mass"):
        if m in d.columns:
            r = rv.matched_gap(T, R, m, "s_n5_class")
            if r:
                rows.append(dict(check="mass share, common support", **r))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N23  refining instead of mining for the rare earths (IEA 2024: China about 91% of refined magnet rare earths)
# --------------------------------------------------------------------------------------
def refining_sensitivity(master, summ, china_refined=0.91, ref="MP_known", target="GNoME"):
    import crm_v3 as v3
    s2 = summ.copy()
    ri = s2.element.isin(REE) & s2.hhi_new.notna()
    s2.loc[ri, "hhi_new"] = (100 * china_refined) ** 2
    s2.loc[ri, "china_share"] = china_refined
    s2.loc[ri, "top_share"] = china_refined
    keep = master[master.group.isin([target, ref])][["group", "composition", "s_n5_class"]].copy()
    uc = keep[["composition"]].drop_duplicates()
    a = v3.add_country_metrics(uc, summ).set_index("composition"); b = v3.add_country_metrics(uc, s2).set_index("composition")
    ok = rv.support_types(keep, ref, 100, "s_n5_class")
    k = keep[keep.s_n5_class.isin(ok)]
    rows = []
    for lab, src in (("mining (paper)", a), ("refining for rare earths", b)):
        x = k.join(src[["hhi_new", "china_frac", "conc_frac"]], on="composition")
        T, R = x[x.group == target], x[x.group == ref]
        for m in ("hhi_new", "china_frac", "conc_frac"):
            r = rv.matched_gap(T, R, m, "s_n5_class")
            if r:
                rows.append(dict(supply_data=lab, **r))
        rows.append(dict(supply_data=lab, metric="HHI 90th percentile of known", target=float(R.hhi_new.quantile(0.9)),
                         ref_matched=float((T.hhi_new > R.hhi_new.quantile(0.9)).mean())))
    return pd.DataFrame(rows)


def download_mp_symmetry(lake="/root/mp_lake",
                         key="collections/summary/version=2026-09-28/part-00000-2cc5f2cc-2a79-4051-b013-2f9dec6a302e-c000.zstd.parquet"):
    """Fetch the Materials Project summary file (with space groups) from the public AWS open-data bucket; no API key needed."""
    import os, boto3, botocore
    os.makedirs(f"{lake}/summary", exist_ok=True)
    out = f"{lake}/summary/summary.parquet"
    if not os.path.exists(out):
        s3 = boto3.client("s3", config=botocore.config.Config(signature_version=botocore.UNSIGNED))
        s3.download_file("materialsproject-build", key, out)
    return out


SHANNON_CN6_3PLUS = {"Sc": 0.745, "Y": 0.900, "La": 1.032, "Ce": 1.01, "Pr": 0.99, "Nd": 0.983, "Sm": 0.958, "Eu": 0.947,
                     "Gd": 0.938, "Tb": 0.923, "Dy": 0.912, "Ho": 0.901, "Er": 0.89, "Tm": 0.88, "Lu": 0.861}


def radius_regression_robustness(n7, fine=None):
    """N24: the 4f coefficient under other ratios, weights, radii and with each element left out."""
    import statsmodels.api as sm
    base = n7[n7.element.isin(SHANNON_CN8_3PLUS)].rename(columns={"ratio_type_matched": "ratio", "ratio_ci_low": "lo", "ratio_ci_high": "hi"})[["element", "ratio", "lo", "hi"]]
    rows = []
    def fit(d, radii, lab, wls=False):
        d = d.copy(); d["y"] = np.log2(d.ratio); d["rad"] = d.element.map(radii); d["val4f"] = d.element.isin(VAL4F).astype(float)
        X = sm.add_constant(d[["rad", "val4f"]])
        m = sm.WLS(d.y, X, weights=1 / ((np.log2(d.hi) - np.log2(d.lo)) / 3.92) ** 2).fit() if wls else sm.OLS(d.y, X).fit()
        ci = m.conf_int().loc["val4f"]
        rows.append(dict(variant=lab, n=len(d), coef_4f_kept=m.params["val4f"], ci_low=ci[0], ci_high=ci[1], p=m.pvalues["val4f"],
                         coef_radius=m.params["rad"], r2=m.rsquared))
    nosc = lambda d: d[d.element != "Sc"]
    fit(nosc(base), SHANNON_CN8_3PLUS, "main ratios, CN8 radii, without Sc (paper)")
    fit(base, SHANNON_CN8_3PLUS, "main ratios, CN8 radii, with Sc")
    fit(nosc(base), SHANNON_CN8_3PLUS, "weighted by bootstrap CI (WLS), without Sc", True)
    fit(nosc(base[~base.element.isin(["Eu", "Ce"])]), SHANNON_CN8_3PLUS, "without Eu and Ce (often not 3+), without Sc")
    fit(nosc(base), SHANNON_CN6_3PLUS, "CN6 radii, without Sc")
    if fine is not None:
        f = fine[fine.element.isin(SHANNON_CN8_3PLUS)].rename(columns={"ratio_ci_low": "lo", "ratio_ci_high": "hi"})[["element", "ratio", "lo", "hi"]]
        fit(nosc(f), SHANNON_CN8_3PLUS, "finer-type ratios, CN8 radii, without Sc")
        fit(nosc(f), SHANNON_CN8_3PLUS, "finer-type ratios, WLS, without Sc", True)
    for e in sorted(set(nosc(base).element)):
        fit(nosc(base[base.element != e]), SHANNON_CN8_3PLUS, f"leave out {e}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N25  metal-only sub-types against larger computed references (other databases, computed MP)
# --------------------------------------------------------------------------------------
def metal_only_vs_computed(mf):
    m = mf.copy()
    m.loc[m.group.str.startswith("EXT_"), "group"] = "other databases"
    out = []
    for ref in ("MP_known", "MP_theoretical", "other databases"):
        r = metal_only_breakdown(m, n_list=(3, 4, 5), ref=ref)
        out.append(r.assign(reference=ref))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------------------
# N26  how densely rare-earth skeletons are filled: robustness and computed controls
# --------------------------------------------------------------------------------------
def skeleton_density_robust(mk, seed=0):
    rng = np.random.default_rng(seed)
    d = mk.copy()
    d.loc[d.group.str.startswith("EXT_"), "group"] = "other databases"
    els = pd.Series(d["elements"].unique())
    d["_sys_key"] = d["elements"].map(dict(zip(els, els.map(lambda s: ",".join(sorted(s.split(",")))))))
    rows = []
    for g in ("GNoME", "MP_known", "MP_theoretical", "other databases"):
        x = d[d.group == g]
        if not len(x):
            continue
        for lab, sub in (("rare earth", x[x.has_ree.astype(bool)]), ("no rare earth", x[~x.has_ree.astype(bool)])):
            sk = sub.groupby("_fam_key").agg(systems=("_sys_key", "nunique"), compounds=("_sys_key", "size"))
            c = sk.compounds.sort_values()
            k = int(0.05 * len(c))
            rows.append(dict(group=g, skeletons=lab, n_skeletons=len(sk), n_compounds=len(sub), mean_compounds=c.mean(), median_compounds=c.median(),
                             p90_compounds=c.quantile(0.9), trimmed_mean_5pct=c.iloc[k:len(c) - k].mean() if len(c) > 20 else np.nan,
                             mean_systems=sk.systems.mean(), share_skeletons_ge10=(c >= 10).mean()))
    # size-matched: subsample GNoME rare-earth compounds to the known count, 20 times
    g = d[(d.group == "GNoME") & d.has_ree.astype(bool)]; k = d[(d.group == "MP_known") & d.has_ree.astype(bool)]
    vals = []
    for _ in range(20):
        s = g.iloc[rng.choice(len(g), len(k), replace=False)]
        vals.append(s.groupby("_fam_key").size().mean())
    rows.append(dict(group="GNoME, subsampled to known size (20 draws)", skeletons="rare earth", n_compounds=len(k),
                     mean_compounds=float(np.mean(vals)), p90_compounds=float(np.std(vals))))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N27  template pairs with intervals, including Y against La, Ce and Gd
# --------------------------------------------------------------------------------------
def template_pairs_ci(mk, ref="MP_known", target="GNoME"):
    d = mk[mk.group.isin([target, ref]) & mk.has_ree.astype(bool)].copy()
    n_re = d["elements"].map(lambda s: sum(e in REE for e in s.split(",")))
    one = d[n_re == 1].copy(); one["_re"] = one["elements"].map(lambda s: next(e for e in s.split(",") if e in REE))
    tmpl = {g: one[one.group == g].groupby("_ln_key")["_re"].apply(set) for g in (target, ref)}
    pairs = [("Tb", "Gd"), ("Ho", "Y"), ("Dy", "Y"), ("Er", "Y"), ("Lu", "Y"), ("Nd", "La"), ("Sm", "Gd"),
             ("Y", "La"), ("Y", "Gd"), ("Y", "Ce"), ("Ho", "Gd"), ("Pr", "La"), ("Pr", "Ce")]
    rows = []
    for a, b in pairs:
        c = {}
        for g in (target, ref):
            t = tmpl[g]; ha, hb = t.map(lambda x: a in x), t.map(lambda x: b in x)
            c[g] = (int((ha & ~hb).sum()), int((hb & ~ha).sum()), int((ha & hb).sum()))
        (a1, b1, _), (a0, b0, _) = c[target], c[ref]
        orr = (a1 / b1) / (a0 / b0) if min(a1, b1, a0, b0) > 0 else np.nan
        se = math.sqrt(1 / a1 + 1 / b1 + 1 / a0 + 1 / b0) if min(a1, b1, a0, b0) > 0 else np.nan
        rows.append(dict(pair=f"{a} vs {b}", gnome_only_a=a1, gnome_only_b=b1, gnome_both=c[target][2], known_only_a=a0, known_only_b=b0,
                         known_both=c[ref][2], gnome_ratio=a1 / b1 if b1 else np.nan, known_ratio=a0 / b0 if b0 else np.nan,
                         fold=orr, ci_low=orr * math.exp(-1.96 * se) if se == se else np.nan, ci_high=orr * math.exp(1.96 * se) if se == se else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N28  near-hull odds for compounds with a single rare earth, element by element
# --------------------------------------------------------------------------------------
def stability_single_re(mf, margin_col="e_decomp_mp", thr_meV=25.0, strata="s_n5_class"):
    g = mf[mf.group == "GNoME"].dropna(subset=[margin_col]).copy()
    n_re = g["elements"].map(lambda s: sum(e in REE for e in s.split(",")))
    g = g[n_re <= 1].copy()
    g["_re"] = g["elements"].map(lambda s: next((e for e in s.split(",") if e in REE), "none"))
    g["near"] = (-1000 * g[margin_col].astype(float)) < thr_meV
    rows = []
    for e in sorted(set(g._re) - {"none"}):
        y = g[g._re.isin([e, "none"])].copy(); y["flag"] = y._re == e
        o, lo, hi = mh_or(y, "flag", "near", strata)
        rows.append(dict(element=e, re_class=re_class(e), n=int(y.flag.sum()), or_near_vs_no_re=o, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N29  hold-threshold sweep with the calibrated supply flag
# --------------------------------------------------------------------------------------
def hold_sweep(master, G, egj, app_perf, perf_fn, conf_col, margin_col="e_decomp_mp", thresholds=(0, 5, 10, 25, 50), conf_min=0.5, trim_top=0.01):
    known = master[master.group == "MP_known"]; q90 = float(known["hhi_new"].astype(float).dropna().quantile(0.90))
    rows = []
    g = G.dropna(subset=[margin_col])
    add = G[["gnome_id", "has_f_in_core", margin_col] + [c for c in ("conc_frac", "hhi_new") if c in G.columns]]
    e = egj.drop(columns=[c for c in add.columns if c != "gnome_id" and c in egj.columns]).merge(add, on="gnome_id", how="left")
    for h in thresholds:
        lane = pd.Series(lanes_variant(g, margin_col, h, "known q", q90))
        rows.append(dict(hold_meV=h, set="all GNoME", subset="", share_pass=float((lane == "pass").mean()),
                         share_hold=float(lane.str.startswith("hold").mean())))
        for (app, sub), d in e.groupby(["application", "subset"]):
            if app not in app_perf:
                continue
            d = d.copy(); d["perf"] = perf_fn(d, app)
            if conf_col in d.columns:
                d = d[pd.to_numeric(d[conf_col], errors="coerce") >= conf_min]
            d = d.dropna(subset=["perf", margin_col]).drop_duplicates("gnome_id")
            if len(d) < 30:
                continue
            d = d[d["perf"] <= d["perf"].quantile(1 - trim_top)].sort_values("perf", ascending=False)
            d["lane"] = lanes_variant(d, margin_col, h, "known q", q90)
            allp = d.head(10)["perf"].mean(); passp = d[d.lane == "pass"].head(10)["perf"].mean()
            rows.append(dict(hold_meV=h, set=app, subset=sub, share_pass=float((d.lane == "pass").mean()),
                             perf_all=allp, perf_pass=passp, rel_loss=float((allp - passp) / abs(allp)) if allp else np.nan))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N30  a disorder control that is not specific to rare earths: merge 3d transition-metal sites
# --------------------------------------------------------------------------------------
TM3D = {"Cr", "Mn", "Fe", "Co", "Ni"}


def merged_key_tm(comp_str):
    c = ca.parse_composition(comp_str); out = {}
    for e, v in c.items():
        k = "TM" if e in TM3D else e
        out[k] = out.get(k, 0.0) + v
    tot = sum(out.values())
    return ";".join(sorted(f"{e}:{v / tot:.4f}" for e, v in out.items()))


def tm_merge_control(mf, ref="MP_known", target="GNoME", min_ref=100, strata="s_n5_class"):
    d = mf[mf.group.isin([target, ref])].copy()
    comp = pd.Series(d["composition"].unique())
    d["_tkey"] = d["composition"].map(dict(zip(comp, comp.map(merged_key_tm))))
    agg = {m: "max" for m in ("has_ree", "has_f_in_core", "has_pgm")}
    agg.update({"crm_eu_atom": "mean", strata: "first"})
    u = d.groupby(["group", "_tkey"]).agg(agg).reset_index()
    for m in ("has_ree", "has_f_in_core", "has_pgm"):
        u[m] = u[m].astype(bool)
    ok = rv.support_types(u, ref, min_ref, strata)
    rows = []
    for lab, src in (("every entry", d), ("3d transition-metal sites merged (Cr, Mn, Fe, Co, Ni)", u)):
        T = src[(src.group == target) & src[strata].isin(ok)]; R = src[(src.group == ref) & src[strata].isin(ok)]
        for m in METRICS:
            r = rv.matched_gap(T, R, m, strata)
            if r:
                rows.append(dict(counting=lab, n_target_total=int((src.group == target).sum()), **r))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# N31  calibrated lanes and HHI ranking with refining data for the rare earths
# --------------------------------------------------------------------------------------
def with_refining_hhi(df, summ, china_refined=0.91):
    import crm_v3 as v3
    s2 = summ.copy()
    ri = s2.element.isin(REE) & s2.hhi_new.notna()
    s2.loc[ri, "hhi_new"] = (100 * china_refined) ** 2
    s2.loc[ri, "china_share"] = china_refined
    s2.loc[ri, "top_share"] = china_refined
    uc = df[["composition"]].drop_duplicates()
    m = v3.add_country_metrics(uc, s2).set_index("composition")[["hhi_new", "china_frac", "conc_frac"]]
    out = df.drop(columns=[c for c in ("hhi_new", "china_frac", "conc_frac") if c in df.columns]).join(m, on="composition")
    return out


def lanes_refining(master, G, eg, summ, app_perf, perf_fn, conf_col, margin_col="e_decomp_mp"):
    import crm_v3 as v3
    m2 = with_refining_hhi(master, summ)
    g2 = with_refining_hhi(G, summ)
    e2 = v3.eg_join(eg, m2) if eg is not None and len(eg) else None
    lanes = calibrated_lanes(m2, g2, e2, app_perf, perf_fn, conf_col, margin_col).assign(supply_data="refining for rare earths")
    rerank = hhi_reranking(e2, app_perf, perf_fn, conf_col).assign(supply_data="refining for rare earths") if e2 is not None else None
    return lanes, rerank
