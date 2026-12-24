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
        sT, cT, wT, vT, _ = pack[target]; sR, cR, wR, vR, _ = pack[ref]
        ww_T = wT * bT[cT]; ww_R = wR * bR[cR]
        nT = np.bincount(sT, ww_T, K); mT = np.bincount(sT, ww_T * vT, K)
        nR = np.bincount(sR, ww_R, K); mR = np.bincount(sR, ww_R * vR, K)
        ok = (nT > 0) & (nR > 0)
        pi = nT[ok] / nT[ok].sum()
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
    d["mp_bin"] = pd.cut(d["mp_margin_meV"], [-np.inf, 10, 25, 50, np.inf],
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
