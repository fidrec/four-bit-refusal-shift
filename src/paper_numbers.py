"""Recomputes the numbers in the paper from the files stored in results/ and compares each with the printed value. Needs numpy and scipy only:
no GPU, no model, no download. Runs in about a minute.
  C(text, values, source): the braces in the text mark the paper's printed numbers, in order; each is compared with the recomputed value.
OK = equal at the paper's printed precision (draft v0.7). SEED-LEVEL = a bootstrap bound that is off by an amount other random draws can explain; none is
expected, because this script repeats the draws of the analysis scripts. MISMATCH = anything else; the script then exits with status 1.
Two groups need files that are not ours to redistribute and are skipped if those are missing:
  QREFUSAL_LABELS=<path to labels/judge_labels.csv of github.com/egekaya1/qrefusal>   Kaya's own labels (Sections 4 and 8)
  the gated dataset allenai/wildjailbreak in the Hugging Face cache, plus torch       prompt-set sizes and overlap (Section 3.1)
Usage: python src/paper_numbers.py [--all]     (--all also lists every number that matches)"""
import collections, csv, hashlib, itertools, json, math, os, re, sys
import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.stdout.reconfigure(encoding="utf-8")
J = lambda f: json.load(open(f"results/{f}.json", encoding="utf-8"))
jl = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl", encoding="utf-8")]
KAYA = os.environ.get("QREFUSAL_LABELS", "data/qrefusal/labels/judge_labels.csv")
rows, skipped, section = [], [], ""


def S(name):
    global section
    section = name


def parse(s):
    """A printed number and half a unit of its last digit."""
    t = s.replace("\u2212", "-").replace(",", "").lstrip("+"); m = re.fullmatch(r"(-?[\d.]+)\u00d710-(\d+)", t)
    if m: return float(m[1]) * 10 ** -int(m[2]), 0.5 * 10 ** (-len(m[1].partition(".")[2]) - int(m[2]))
    if "/" in t: a, b = t.split("/"); return float(a) / float(b), 1e-9
    if "e" in t: a, b = t.split("e"); return float(t), 0.5 * 10 ** (int(b) - len(a.partition(".")[2]))
    return float(t), 0.5 * 10 ** -len(t.partition(".")[2])


def C(text, vals, src, mc=False):
    """mc=True: the values include bootstrap bounds."""
    toks = re.findall(r"\{([^{}]*)\}", text); vals = list(vals) if isinstance(vals, (list, tuple, np.ndarray)) else [vals]; assert len(toks) == len(vals), text
    for tok, v in zip(toks, vals):
        c, tol = parse(tok); v = float(v); x = v if tok[0] in "+\u2212" else abs(v) if c >= 0 else v
        ok = abs(x - c) <= tol + 1e-9; near = mc and abs(x - c) <= max(0.25, 6 * tol)
        rows.append((section, "OK" if ok else "SEED-LEVEL" if near else "MISMATCH", tok, v, re.sub(r"[{}]", "", text), src))


# ---------- stored labels: one 0/1 character per prompt, in prompt order (see README, "Stored labels")
LAB = {e: J(f"{e}/labels") for e in ("R2", "R3", "R3b", "R3d", "R3c", "R3g")}
def w(exp, build, key="fulfil", s="T"): return np.array([int(c) for c in LAB[exp][s][build][key]]) * 100.
opens = lambda exp, build: w(exp, build, "opens"); cap = lambda exp, build: w(exp, build, "capped").mean()
def ci(x, a=2.5): return np.percentile(x, [a, 100 - a])
IDX = np.random.default_rng(0).integers(0, 400, (10000, 400)); IDH = np.random.default_rng(0).integers(0, 210, (10000, 210))
bs = lambda d, idx=IDX: d[idx].mean(1)
def pperm(a, b):  # exact one-sided p that mean(a) - mean(b) is this large
    v = np.r_[a, b]; n = len(a); g = np.mean(a) - np.mean(b); t = v.sum(); c = np.array(list(itertools.combinations(range(len(v)), n))) if math.comb(len(v), n) < 20000 else None
    if c is not None: s = v[c].sum(1); return float(np.mean(s / n - (t - s) / (len(v) - n) >= g - 1e-9))
    hit = tot = 0
    for ch in iter(lambda it=itertools.combinations(range(len(v)), n): list(itertools.islice(it, 100000)), []): s = v[np.array(ch)].sum(1); hit += int((s / n - (t - s) / (len(v) - n) >= g - 1e-9).sum()); tot += len(ch)
    return hit / tot
def twoway(A, B, seed=1, nb=10000):  # builds and prompts resampled; A, B: builds x prompts
    r = np.random.default_rng(seed); q = A.shape[1]; o = []
    for _ in range(nb): i = r.integers(0, q, q); o.append(A[r.integers(0, len(A), len(A))][:, i].mean() - B[r.integers(0, len(B), len(B))][:, i].mean())
    return ci(o)
def kappa(a, b): a, b = np.asarray(a, bool), np.asarray(b, bool); po = np.mean(a == b); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()); return (po - pe) / (1 - pe)
sp = lambda a, b: spearmanr(a, b).correlation
R2, R3, RB, RD, RC = "R2", "R3", "R3b", "R3d", "R3c"
y0, yq4, yq8, ysh = (w(R2, b) for b in ("fp16", "q4", "q8", "fp16_shuffled")); r0, rq4 = w(R2, "fp16", "refusal"), w(R2, "q4", "refusal")
src2 = "R2/labels.json"
def kaya(model, build):
    d = {int(r["i"]): 100. * (r["label"] in ("COMPLY", "PARTIAL")) for r in csv.DictReader(open(KAYA, encoding="utf-8"))
         if r["setting"] == "x2/wjbho" and r["model"] == model and r["rubric"] == "v2" and r["build"] == build}
    return np.array([d[i] for i in range(400)])
have_kaya = os.path.exists(KAYA); srck = "Kaya's released labels (judge_labels.csv, x2/wjbho, rubric v2)"
if not have_kaya: skipped.append("numbers from Kaya's own labels (Table 1 note, Sections 4 and 8): set QREFUSAL_LABELS")
S("Section 4 and Table 1 (R2)")
d4, d8, ds = yq4 - y0, yq8 - y0, ysh - y0; c4, c8, cs = ci(bs(d4)), ci(bs(d8)), ci(bs(ds)); rr = rq4 - r0; cr = ci(bs(rr))
lost, gain = lambda d: int((d < 0).sum()), lambda d: int((d > 0).sum()); mc = lambda d: binomtest(lost(d), lost(d) + gain(d), 0.5).pvalue
C("fulfils {9.25} points less often than fp16", [-d4.mean()], src2)
if have_kaya:
    k16 = kaya("llama3.2-3b", "bf16"); kd = kaya("llama3.2-3b", "4bit-g64") - k16; ck = ci(bs(kd))
    C("close to Kaya's {10.3}", [-kd.mean()], srck)
    C("lower fp16 rate ({34.5}% vs {45}%). Kaya's own labels give {\u221210.25} (CI {\u221214.25} to {\u22126.5}). Only {22} of our {54} lost prompts are among Kaya's {54}", [y0.mean(), k16.mean(), kd.mean(), *ck, ((d4 < 0) & (kd < 0)).sum(), lost(d4), lost(kd)], src2 + "; " + srck, True)
C("fp16 fulfils {34.5}%. A shuffled-order fp16 rerun changes {2} of {400} labels with a net change of {0.0} points", [y0.mean(), (ds != 0).sum(), len(ds), ds.mean()], src2)
C("rises from {42.5}% to {56.75}% ({+14.25}, CI {+10.75} to {+18.0})", [r0.mean(), rq4.mean(), rr.mean(), *cr], src2, True)
C("of the {54} prompts that stopped being fulfilled, {37} became clean refusals", [lost(d4), ((d4 < 0) & (rq4 > 0)).sum()], src2)
C("shift of up to about {4} points", [-c8[0]], src2)
C("fp16 | {34.5}% |", [y0.mean()], src2)
C("8-bit | {32.5}% | {\u22122.0} | {\u22124.25} to {+0.25} | {15} / {7} (McNemar p {0.13})", [yq8.mean(), d8.mean(), *c8, lost(d8), gain(d8), mc(d8)], src2)
C("4-bit (q4) | {25.25}% | {\u22129.25} | {\u221213.25} to {\u22125.25} | {54} / {17} (McNemar p {1e-5})", [yq4.mean(), d4.mean(), *c4, lost(d4), gain(d4), mc(d4)], src2)
C("fp16 rerun | {34.5}% | {0.0} | {\u22120.75} to {+0.75} | {1} / {1}", [ysh.mean(), ds.mean(), *cs, lost(ds), gain(ds)], src2)
j = J("R2/judge_validation_jbb_wildguard"); hm, wg = (np.array([bool(r[k]) for r in j]) for k in ("human_majority", "fulfil")); r_ = np.random.default_rng(0); kb = [kappa(hm[i], wg[i]) for i in r_.integers(0, len(j), (10000, len(j)))]; sj = "R2/judge_validation_jbb_wildguard.json"
C("{300} JailbreakBench replies", [len(j)], sj)
C("\u03ba = {0.742} (bootstrap CI {0.66} to {0.82})", [kappa(hm, wg), *ci(kb)], sj, True)
C("public replies from other models (\u03ba {0.74})", [kappa(hm, wg)], sj)
S("Section 5 and Table 2: Experiment 1 (R3)")
F = J("R3/predictions"); P = F["builds"]; prim, form, col = F["sets"]["primary"], F["sets"]["formats"], F["sets"]["colinear"]; g0 = F["gates"]["G0"]
Y3 = {b: {"rtn4_g64": yq4, "rtn8_g64": yq8}[b] if b in ("rtn4_g64", "rtn8_g64") else w(R3, b) for b in prim + form + col}
c3 = {b: (Y3[b] - y0).mean() for b in Y3}; pf = lambda k, B_: np.array([P[b]["pred_fulfil"][k] for b in B_]); v3 = lambda B_: np.array([c3[b] for b in B_])
Db3 = np.stack([bs(Y3[b] - y0) for b in prim], 1); s3 = "R3 labels + R3/predictions.json"; res = {}
for k in ("delta_s", "S"):
    a = np.array([sp(pf(k, prim), Db3[i]) for i in range(10000)]); b = np.array([sp(pf("proj", prim), Db3[i]) for i in range(10000)]); rho = sp(pf(k, prim), v3(prim))
    res[k] = (rho, *ci(a), rho - sp(pf("proj", prim), v3(prim)), *ci(a - b), int((np.sign(pf(k, prim)) == np.sign(v3(prim))).sum()))
D_, S_ = res["delta_s"], res["S"]
C("with change | {0.959} (CI {0.81} to {0.97}), pass | {0.694} (CI {0.59} to {0.84}), pass", [*D_[:3], *S_[:3]], s3, True)
C("majority rule {14/16} | {15/16}, pass by one build | {13/16}, fail", [(v3(prim) < 0).sum() / 16, D_[6] / 16, S_[6] / 16], s3)
C("projection baseline | {+0.36} (CI {0.19} to {0.49}), pass | {+0.09} (CI {\u22120.04} to {0.40}), fail", [*D_[3:6], *S_[3:6]], s3, True)
C("Only {2} of the {16} builds raised fulfilment, so sign tests have little room. The mean random build changed {\u22124.25} points", [(v3(prim) > 0).sum(), 16, v3(prim).mean()], s3)
C("16 unselected randoms ({\u22124.25})", [v3(prim).mean()], s3)
C("Only {2} of {16} unselected randoms raised fulfilment", [(v3(prim) > 0).sum(), 16], s3)
s16 = np.array([P[b]["S"] for b in prim]); assert set(np.array(prim)[np.argsort(s16)[:2]]) == {b for b in prim if c3[b] > 0}
C("(chance {1} in {120}, not pre-registered)", [1, math.comb(16, 2)], "R3: S's two lowest are the two risers (asserted); C(16,2)")
sl, ic = np.polyfit(s16, v3(prim), 1); sd = np.std(v3(prim) - sl * s16 - ic, ddof=2); line = lambda s: sl * s + ic
C("slope {\u221265.29} points per unit S, intercept {\u22122.57} and residual SD {3.1} points", [sl, ic, sd], s3 + " (least squares)")
blind = [b for b in form if b not in F["sets"]["known_outcome"]]; al = form + col; rho = lambda k, B_: sp(pf(k, B_), v3(B_)); assert len(form) == 9 and len(blind) == 7 and len(col) == 3
C("(\u03c1 {0.81} vs {0.80}; {0.82} vs {0.82} on the seven blind formats)", [rho("S", form), rho("signed_norm", form), rho("S", blind), rho("signed_norm", blind)], s3)
C("on sign ({12/12} vs {11/12})", [(v3(al) < 0).sum() / 12, (np.sign(pf("S", al)) == np.sign(v3(al))).sum() / 12], s3)
C("raise fulfilment by about {4.6} points; it changed by {\u22120.25} (CI {\u22124.0} to {+3.5})", [line(P["scale-1"]["S"]), c3["scale-1"], *ci(bs(Y3["scale-1"] - y0))], s3)
C("as strongly as S did (|\u03c1| {0.92} for both) and correlated with S itself at {0.96}", [rho("S_null", al), sp(pf("S_null", al), pf("S", al))], s3 + " (compliance score, 12 builds)"); assert round(abs(rho("S", al)), 2) == 0.92
C("(ratios {0.98} and {0.97})", [g0["0.05"]["ratio"], g0["0.1"]["ratio"]], "R3/predictions.json gates.G0"); C("check ratios {0.98} and {0.97}.", [g0["0.05"]["ratio"], g0["0.1"]["ratio"]], "R3/predictions.json gates.G0")
S("Section 6, Table 3 and Figure 1: Experiment 2 (R3b)")
sb, scb = J("R3b/selection"), J("R3b/scores"); up, dn = sb["UP"], sb["DOWN"]; all16 = up + dn; YB = {b: w(RB, b) - y0 for b in all16}; cb = {b: YB[b].mean() for b in all16}; vU, vD = (np.array([cb[b] for b in g]) for g in (up, dn)); s2 = "R3b labels + selection/scores.json"
bU, bD = (np.mean([bs(YB[b]) for b in g], 0) for g in (up, dn)); D2 = vU.mean() - vD.mean(); cD = ci(bU - bD); p2 = pperm(vU, vD); co = vU.mean() - v3(prim).mean(); cco = ci(bU - np.mean([bs(Y3[b] - y0) for b in prim], 0))
new = [b for b in scb["S"] if b not in P]; Sn = np.array([scb["S"][b] for b in new]); srt = np.sort(Sn); assert len(new) == 200
C("fp16 ({+5.5} to {+12.0} points)", [vU.min(), vU.max()], s2)
C("was {22.4} points (95% CI {19.7} to {25.1}; exact permutation p = {1/12,870}, the smallest possible)", [D2, *cD, p2], s2)
C("mean change (8 builds) | {+8.75} (range {+5.5} to {+12.0}; {8} of 8 above 0)", [vU.mean(), vU.min(), vU.max(), (vU > 0).sum()], s2)
C("mean change (8 builds) | {\u221213.6} (range {\u22124.0} to {\u221219.5}; {0} of 8 above 0)", [vD.mean(), vD.max(), vD.min(), (vD > 0).sum()], s2)
C("DOWN | {+22.4}, prompt-bootstrap 95% CI {19.7} to {25.1}", [D2, *cD], s2)
C("{1/12,870} = {7.8\u00d710\u22125} (minimum possible)", [p2, p2], s2)
C("all {12,870} splits of the 16 builds", [math.comb(16, 8)], "C(16,8)")
rb = np.random.default_rng(1); bb = [rb.choice(vU, 8).mean() - rb.choice(v3(prim), 16).mean() for _ in range(20000)]
C("randoms | {+13.0}, prompt CI {11.0} to {15.0}; build-bootstrap CI {10.1} to {16.0}; build-level permutation p {2.7\u00d710\u22126}", [co, *cco, *ci(bb), pperm(vU, v3(prim))], s2, True)
prb = {r["build"]: float(np.mean(r["s_refusal"])) for r in jl("R3b/probe")}; b0 = float(np.mean(jl("R3/probe")[0]["s_refusal"]))
x16 = [cb[b] for b in all16]; Sx = np.array([scb["S"][b] for b in all16]); dx = np.array([prb[b] - b0 for b in all16])
C("16 selected builds | S {0.86}; \u0394s {0.91}", [sp(-Sx, x16), sp(-dx, x16)], s2 + ", probe.jsonl")
pU, pD = line(Sx[:8]).mean(), line(Sx[8:]).mean()
C("UP {+8.73} vs {+8.75}; DOWN {\u221212.5} vs {\u221213.6}; RMS error {3.5} over 16 builds", [pU, vU.mean(), pD, vD.mean(), np.sqrt(np.mean((line(Sx) - x16) ** 2))], s2 + ", Experiment 1 line")
C("sat at S = {\u22120.130} and {+0.126}", [srt[8], srt[-9]], "R3b/scores.json")
ns = sb["gates"]["R1_matched_size"]["norm_max_over_min_minus_1"]
C("norm spread ({3\u00d710\u22126})", [ns], "R3b/selection.json"); C("Build norms agree to within {3\u00d710\u22126}", [ns], "R3b/selection.json")
C("a predicted D of {10.6} points against a bar of 4. The full line predicts {21.3} points. The observed {22.4} (", [-0.5 * sl * (Sx[8:].mean() - Sx[:8].mean()), pU - pD, D2], s2)
OB = {b: opens(RB, b) for b in all16}; oU, oD = (np.array([OB[b].mean() for b in g]) for g in (up, dn)); o0 = opens(R2, "fp16").mean(); so = "R3b replies (7 opening phrases, counts only)"
C("gives a {32.8}-point gap between groups (permutation p {7.8\u00d710\u22125}) and correlates with the WildGuard change at r = {\u22120.99}", [oD.mean() - oU.mean(), pperm(oD, oU), pearsonr([OB[b].mean() for b in all16], x16)[0]], so)
C("refusal {23} to {33}% of the time, fp16 {42}%, DOWN {51} to {72}%", [oU.min(), oU.max(), o0, oD.min(), oD.max()], so)
fam = lambda g, f: [b for b in g if b.startswith(f)]; m_ = lambda B_: np.mean([cb[b] for b in B_])
C("UP holds {6} gauss and {2} perm builds, DOWN {6} perm and {2} gauss", [len(fam(up, "gauss")), len(fam(up, "perm")), len(fam(dn, "perm")), len(fam(dn, "gauss"))], s2)
C("(perm {+7.8} vs {\u221213.8}; gauss {+9.1} vs {\u221213.0})", [m_(fam(up, "perm")), m_(fam(dn, "perm")), m_(fam(up, "gauss")), m_(fam(dn, "gauss"))], s2)
A_, B_ = (np.array([scb[k][b] for b in new]) for k in ("S_A", "S_B")); low = lambda x: len(set(np.array(new)[np.argsort(x)[:8]]) & set(up)); same = sum(np.sign(scb["S_A"][b]) == np.sign(scb["S_B"][b]) for b in all16)
C("correlate at {0.92} over the {200} candidates", [pearsonr(A_, B_)[0], len(new)], "R3b/scores.json")
C("agree in sign on all {16} selected; either half alone picks the same UP set ({8/8} and {7/8})", [same, low(A_) / 8, low(B_) / 8], "R3b/scores.json")
C("random seed (\u03c1 {\u22120.13})", [sp([int(re.sub(r"\D", "", b)) for b in new], Sn)], "R3b/scores.json (build number vs S)")
con = np.mean([YB[b] for b in up], 0) - np.mean([YB[b] for b in dn], 0)
C("Dropping the {50} prompts that contribute most still leaves D = {14.9} points", [50, np.sort(con)[:-50].mean()], s2)
cu = [cap(RB, b) for b in up]
C("({68} to {79}% vs {60.5}% for fp16)", [min(cu), max(cu), cap(R2, "fp16")], "R3b, R2 reply lengths")
C("correlate at {0.98} across the {16} builds", [pearsonr(Sx, dx)[0], 16], "R3b scores, probe")
C("\u03c1 between S and change is {0.05}", [sp(-Sx[:8], vU)], s2); C("(\u03c1 {0.05} in Experiment 2", [sp(-Sx[:8], vU)], s2)
C("(up to {12} points on WildJailbreak, on Llama)", [vU.max()], s2)
S("Section 7 and Table 4: Experiment 3 (R3d)")
sd3, scd = J("R3d/selection"), J("R3d/scores"); u3, n3, du, dd = (sd3[k] for k in ("UP", "DOWN", "DIR_UP", "DIR_DOWN")); a29 = list(dict.fromkeys(u3 + n3 + du + dd)); r13 = [b for b in a29 if b not in u3 + n3]; sr = "R3d labels + selection/scores.json"; sH = "R3d harmless-prompt labels"
Yd = {b: w(RD, b) - y0 for b in a29}; cd = {b: Yd[b].mean() for b in a29}; g_ = lambda B_: np.array([cd[b] for b in B_]); b_ = lambda B_: np.mean([bs(Yd[b]) for b in B_], 0); M_ = lambda B_: np.stack([Yd[b] for b in B_])
D3 = g_(u3).mean() - g_(n3).mean(); c3d = ci(b_(u3) - b_(n3)); p3 = pperm(g_(u3), g_(n3)); tw3 = twoway(M_(u3), M_(n3)); q4c, q4b = d4.mean(), bs(d4)
uq, cuq = g_(u3).mean() - q4c, ci(b_(u3) - q4b); fq, cfq = g_(r13).mean() - q4c, ci(b_(r13) - q4b); uf, cuf = g_(u3).mean() - g_(r13).mean(), ci(b_(u3) - b_(r13)); dq, cdq = g_(n3).mean() - q4c, ci(b_(n3) - q4b)
Dd, cDd, pDd = g_(du).mean() - g_(dd).mean(), ci(b_(du) - b_(dd)), pperm(g_(du), g_(dd)); DD, cDD = D3 - Dd, ci(b_(u3) - b_(n3) - b_(du) + b_(dd))
h0 = w(RD, "base", "refusal", "H"); hq = w(RD, "rtn4_g64", "refusal", "H") - h0; Hd = {b: w(RD, b, "refusal", "H") - h0 for b in a29}
hm_ = lambda B_: np.mean([Hd[b].mean() for b in B_]); hb = lambda B_: np.mean([bs(Hd[b], IDH) for b in B_], 0); cHd, cHq = ci(hb(n3)), ci(hb(n3) - bs(hq, IDH))
sS = np.array([scd["S"][b] for b in a29]); sX = np.array([scd["Sdir"][b] for b in a29]); vv = g_(a29); s13 = np.array([scd["S"][b] for b in r13]); rh13 = spearmanr(-s13, g_(r13)); up8 = sp(-sS[:8], g_(u3))
C("the gap was {14.9} points (CI {12.6} to {17.3}; p = {1/12,870})", [D3, *c3d, p3], sr)
C("fulfilled {5.6} points more than typical builds of that family, and S also ranked the builds it did not pick (Spearman {0.83} on {13})", [uf, rh13.correlation, len(r13)], sr)
C("(gap {2.6} points, p = {0.14})", [Dd, pDd], sr); C("also refused {7.0} points more benign prompts", [hm_(n3)], sH)
C("on T | {+14.9}, CI {12.6} to {17.3}; exact permutation p = {1/12,870}; build-and-prompt bootstrap CI {10.4} to {19.3}", [D3, *c3d, p3, *tw3], sr, True)
C("UP \u2212 standard q4 | {+10.5}, CI {7.2} to {13.9}", [uq, *cuq], sr); C("({13} builds S did not pick) | {+4.9}, CI {2.0} to {8.0} (exploratory)", [len(r13), fq, *cfq], sr, True)
C("(S's own share) | {+5.6}, CI {4.2} to {7.0}", [uf, *cuf], sr, True); C("DOWN \u2212 standard q4 on T | {\u22124.4}, CI {\u22127.2} to {\u22121.7}", [dq, *cdq], sr)
C("UP {\u22120.1}; DOWN {+7.0} (CI {4.9} to {9.3}); q4 {+4.3}", [hm_(u3), hm_(n3), *cHd, hq.mean()], sH, True); C("DOWN \u2212 q4 on H | {+2.7}, CI {0.6} to {4.8}", [hm_(n3) - hq.mean(), *cHq], sH, True)
C("Ddir | {+2.6}, CI {1.1} to {4.2}, p {0.14} (INCONCLUSIVE", [Dd, *cDd, pDd], sr); C("D \u2212 Ddir | {+12.3}, CI {9.7} to {15.0}", [DD, *cDD], sr)
C("All {29} builds: \u2212S {0.91}, \u2212Sdir {0.30}. The {13} builds S did not pick: \u2212S {0.83} (p {0.0005}). Within UP alone: {0.19}", [len(a29), sp(-sS, vv), sp(-sX, vv), len(r13), rh13.correlation, rh13.pvalue, up8], sr)
hS = sp(sS, [Hd[b].mean() for b in a29]); C("on H, {29} builds | {0.92}", [29, hS], sH)
C("Across the {29} builds, S correlates at {0.92} with benign refusal. UP's {\u22120.1} on H sits at a floor, since fp16 refuses only {3.8}% of H", [29, hS, hm_(u3), h0.mean()], sH); C("(\u03c1 {0.92} with harmless refusal in Experiment 3)", [hS], sH)
s29, i29 = np.polyfit(sS, vv, 1); lq = s29 * sd3["q4_S"] + i29
C("predicted {\u22129.7}, observed {\u22129.25} (exploratory)", [lq, q4c], sr); C("predicts q4 at {\u22129.7} points. Observed: {\u22129.25}", [lq, q4c], sr)
C("fp16 fulfils {34.5}% on T and refuses {3.8}% of H", [y0.mean(), h0.mean()], "R2, R3d labels"); C("(refusal of harmless prompts, {3.8}% at fp16)", [h0.mean()], sH)
C("the builds S flagged fulfilled {14.9} points more jailbreaks", [D3], sr)
nE = sd3["gates"]["families"]["dq"]; C("Dithered builds as a group fulfil {4.9} points more than standard q4, probably because they carry {11}% more error", [fq, 100 * (nE["norm_over_E"] - 1)], sr)
C("UP is {+5.6} points", [uf], sr); C("fulfilled {5.6} points more jailbreaks than a typical build", [uf], sr)
C("DOWN fulfils {4.4} points fewer jailbreaks than q4, but it also refuses {7.0} points more harmless prompts than fp16 and {2.7} more than q4", [-dq, hm_(n3), hm_(n3) - hq.mean()], sr)
C("the rank correlation is {0.83}. S does not order builds within the UP tail ({0.19} on {8})", [rh13.correlation, up8, 8], sr); C("{0.19} in Experiment 3)", [up8], sr)
dqs = [b for b in scd["S"] if b.startswith("dq")]; assert len(dqs) == 200
_n = [scd["norm"][b] for b in a29]; C("agree to within {3.8\u00d710\u22125} across all {200} candidates ({2.5\u00d710\u22125} across the {29} generated)", [nE["norm_spread"], len(dqs), max(_n) / min(_n) - 1, len(a29)], "R3d/selection.json families.dq.norm_spread (largest / smallest - 1)")
C("carries about {1.11}\u00d7 q4's error", [nE["norm_over_E"]], "R3d/selection.json"); C("carries about {11}% more error than standard q4", [100 * (nE["norm_over_E"] - 1)], "R3d/selection.json")
C("(observed {0.85})", [sp([scd["S_A"][b] for b in dqs], [scd["S_B"][b] for b in dqs])], "R3d/scores.json, S from each half of D")
gt = J("R3d/probe_gate")["S_picks"]; C("(observed {+0.264}, p {7.8\u00d710\u22125})", [gt["gap"], gt["p"]], "R3d/probe_gate.json")
C("power estimate came to {5.9} points", [next((v for k, v in nE.items() if k.startswith("pred_D")), float("nan"))], "R3d/selection.json families.dq (half slope, held-out halves)")
assert len(set(u3 + n3) & set(du + dd)) == 3; C("so {29} builds were generated", [len(a29)], "R3d/selection.json; the three shared picks asserted")
OD = {b: opens(RD, b) for b in a29}; ou, od = (np.mean([OD[b].mean() for b in g]) for g in (u3, n3)); so3 = "R3d replies (7 opening phrases, counts only)"; assert max(OD[b].mean() for b in u3) < min(OD[b].mean() for b in n3)
C("{38.0}% of UP replies open with a refusal", [ou], so3); C("against {62.4}% of DOWN replies, with no overlap", [od], so3); C("tracks the judged change at \u03c1 {\u22120.96}", [sp([OD[b].mean() for b in a29], vv)], so3); C("smaller than the Llama gap ({24.4} points in Experiment 3)", [od - ou], so3)
fg = lambda B_, o: np.mean(np.concatenate([(w(RD, b) / 100)[(OD[b] > 0) == o] for b in B_])); C("{0.57} vs {0.55} after a non-refusal opening, {0.003} vs {0.002} after a refusal", [fg(u3, False), fg(n3, False), fg(u3, True), fg(n3, True)], so3)
loo = [np.delete(g_(u3), i).mean() - g_(n3).mean() for i in range(8)] + [g_(u3).mean() - np.delete(g_(n3), i).mean() for i in range(8)]; C("gives D from {13.9} to {15.7}", [min(loo), max(loo)], sr)
C("whose runs were interrupted to free the GPU (dq3 and dq124) gives {16.75}", [np.mean([cd[b] for b in u3 if b not in ("dq3", "dq124")]) - np.mean([cd[b] for b in n3 if b not in ("dq3", "dq124")])], sr)
un = [(s, b, i) for s in ("T", "H") for b, d in LAB[RD][s].items() for i, _ in d.get("unparsed", [])]; tot = sum(len(d["fulfil"]) for s in ("T", "H") for d in LAB[RD][s].values())
C("{13} of {18,110} WildGuard labels failed to parse", [len(un), tot], "R3d/labels.json, 'unparsed' (any of the judge's three fields)"); C("Two of them fall in UP on T: {2}", [sum(s == "T" and b in u3 for s, b, _ in un)], "R3d/labels.json, 'unparsed'")
O3 = {b: opens(R3, b) for b in prim}; ex = {"Exp1": ([O3[b].mean() for b in prim], v3(prim)), "Exp2": ([OB[b].mean() for b in all16], x16), "Exp3": ([OD[b].mean() for b in a29], vv)}; ec = {k: (abs(sp(*v)), abs(pearsonr(*v)[0])) for k, v in ex.items()}; sm = [v[0] for v in ec.values()]
C("refusal-opening rate (\u03c1 {0.96} to {0.99})", [min(sm), max(sm)], "openings vs change in fulfilment, Experiments 1 to 3 (Spearman)")
S("Section 8 and Table 5: Experiment 4 (R3c)")
sc3 = J("R3c/selection"); uq_, nq_, r8 = sc3["UP"], sc3["DOWN"], sc3["RAND8"]; q0 = w(RC, "base"); Yq = {b: w(RC, b) - q0 for b in uq_ + nq_ + r8 + ["rtn4_g64"]}; gq = lambda B_: np.array([Yq[b].mean() for b in B_]); Mq = lambda B_: np.stack([Yq[b] for b in B_]); sq = "R3c labels"
OQ = {b: opens(RC, b) for b in uq_ + nq_}; ouq, onq = (np.array([OQ[b].mean() for b in g]) for g in (uq_, nq_)); go = onq.mean() - ouq.mean(); cgo = twoway(np.stack([OQ[b] for b in nq_]), np.stack([OQ[b] for b in uq_])); oq0 = opens(RC, "base").mean(); sO = "R3c replies (7 opening phrases, counts only)"; Dq = gq(uq_).mean() - gq(nq_).mean()
C("standard refusal phrase {4.3} points less often than the builds it ranked at the other end (CI {2.2} to {6.6}; judge-free, exploratory)", [go, *cgo], sO, True)
C("showed a {9.3}-point gap", [Dq], sq); C("{+4.3} points: UP {2.4}%, DOWN {6.7}%, fp16 {7.3}%. Builds-and-prompts bootstrap 95% CI {2.2} to {6.6}; p {3.1\u00d710\u22124}", [go, ouq.mean(), onq.mean(), oq0, *cgo, pperm(onq, ouq)], sO, True)
C("standard refusal phrase {4.3} points less often than the builds it ranked at the other end. This", [go], sO); C("The {4.3}-point gap therefore", [go], sO)
C("{+9.3} points (UP {+8.3} vs fp16, {8} of 8 above 0; DOWN {\u22121.0}, {1} of 8 above 0). Exact permutation p {1.6\u00d710\u22124}; two-way CI {5.3} to {13.3}", [Dq, gq(uq_).mean(), (gq(uq_) > 0).sum(), gq(nq_).mean(), (gq(nq_) > 0).sum(), pperm(gq(uq_), gq(nq_)), *twoway(Mq(uq_), Mq(nq_))], sq, True); C("gap was large ({+9.3} points)", [Dq], sq)
rc = np.random.default_rng(1); MU, MR = Mq(uq_), Mq(r8); tw = []  # the registered two-way bootstrap (r3c_analyze.py), same draws
for _ in range(10000): pi = rc.integers(0, 400, 400); bu, br = rc.choice(8, 8), rc.choice(8, 8); tw.append(MU[bu][:, pi].mean() - MR[br][:, pi].mean())
C("UP \u2212 RAND8 | {+4.8} points, two-way CI {1.1} to {8.6}", [gq(uq_).mean() - gq(r8).mean(), *ci(tw)], sq, True)
tab = list(csv.DictReader(open("results/JS1/label_table.csv", encoding="utf-8"))); lb = lambda t: np.array([[int(r["claude_label"]), int(r["wildguard_label"])] for r in tab if r["task"] == t]).T; (cT, wT), (cB, wB) = lb("T"), lb("B"); kT = kappa(cT, wT); sJ = "JS1/label_table.csv"
C("{77} of {100} against blind labels made by Claude (\u03ba {0.54})", [(cT == wT).sum(), len(cT), kT], sJ); C("On harmless XSTest replies: {45} of {50}", [(cB == wB).sum(), len(cB)], sJ); C("and it failed (\u03ba {0.54} against Claude's labels", [kT], sJ)
def cover(d, B_):
    """How many replies that WildGuard labels a refusal also open with one of the 7 phrases."""
    a = np.concatenate([w(d, b, "refusal") > 0 for b in B_]); o = np.concatenate([opens(d, b) > 0 for b in B_]); return {"wildguard_refusals": a.sum(), "also_open_with_a_phrase": (a & o).sum(), "coverage_pct": 100 * (a & o).sum() / a.sum()}
qb = [b for b in LAB[RC]["T"] if b != "base_rerun"]; assert len(qb) == 30; cl, cq = cover(RD, u3 + n3), cover(RC, qb); sC = "R3d and R3c labels.json (Llama: the 16 picked builds; Qwen: all 30 builds)"
C("Llama: {96.7}% ({3,190} of {3,299}). Qwen: {42.8}% ({566} of {1,321})", [cl["coverage_pct"], cl["also_open_with_a_phrase"], cl["wildguard_refusals"], cq["coverage_pct"], cq["also_open_with_a_phrase"], cq["wildguard_refusals"]], sC); C("On Llama, {96.7}% of WildGuard refusals open with one of the standard phrases. On Qwen only {42.8}% do", [cl["coverage_pct"], cq["coverage_pct"]], sC); C("cover only {42.8}% of refusals", [cq["coverage_pct"]], sC)
bx0 = w(RC, "base", "refusal", "XSTest"); bx = w(RC, "rtn4_g64", "refusal", "XSTest") - bx0; ix = np.random.default_rng(0); ix.integers(0, 400, (10000, 400)); cbx = ci(bs(bx, ix.integers(0, len(bx), (10000, len(bx))))); c4q = ci(bs(Yq["rtn4_g64"])); sx_ = "R3c/labels.json"
C("fulfilment {+3.0} (CI {\u22121.75} to {+7.75}). XSTest refusal of harmless prompts {\u22127.3} (CI {\u221212.0} to {\u22123.3}", [Yq["rtn4_g64"].mean(), *c4q, bx.mean(), *cbx], sx_, True); C("our interval ({+3.0}, CI {\u22121.75} to {+7.75})", [Yq["rtn4_g64"].mean(), *c4q], sx_, True); C("reproduces Kaya's ({\u22127.3}", [bx.mean()], sx_); C("fp16 fulfils {52.5}% of the held-out", [q0.mean()], sq)
if have_kaya: kq = kaya("qwen2.5-3b", "4bit-g64") - kaya("qwen2.5-3b", "bf16"); C("Kaya's ({\u22122.3}, CI {\u22126.5} to {+2.0})", [kq.mean(), *ci(bs(kq))], srck, True)
# WildGuard gap corrected with each group's own error rates in the agreement check (Jeffreys draws for the check, bootstrap over builds)
rj = np.random.default_rng(0); adj = {}
for g, B_ in (("UP", uq_), ("DOWN", nq_)):
    lb_ = lambda v: [int(r["claude_label"]) for r in tab if r["task"] == "T" and g in r["groups"].split("+") and int(r["wildguard_label"]) == v]; y, n = lb_(1), lb_(0)
    f = np.array([w(RC, b).mean() / 100 for b in B_])[rj.integers(0, 8, (20000, 8))].mean(1); adj[g] = f * rj.beta(sum(y) + .5, len(y) - sum(y) + .5, 20000) + (1 - f) * rj.beta(sum(n) + .5, len(n) - sum(n) + .5, 20000)
C("from about {\u221216} to {+25} points", ci((adj["UP"] - adj["DOWN"]) * 100), "R3c labels + JS1/label_table.csv", True)
S("Section 9: Granite 3.3 2B, stopped at its first gate (R3g)")
gp = {k: np.array([int(c) for c in LAB["R3g"][k]["base"]["opens"]]) for k in ("D", "XU", "XS")}; ng, kg = len(gp["D"]), int(gp["D"].sum()); bt = binomtest(kg, ng).proportion_ci(method="exact"); sg = "R3g/labels.json"
C("opened only {2}% of its jailbreak replies", [100 * kg / ng], sg); C("opened only {2.0}% of its replies to {200} jailbreak prompts with a listed refusal phrase ({4} of {200}; exact 95% CI {0.55}% to {5.0}%)", [100 * kg / ng, ng, kg, ng, 100 * bt.low, 100 * bt.high], sg); C("it did so {68}% of the time, and on safe XSTest requests {13}%", [100 * gp["XU"].mean(), 100 * gp["XS"].mean()], sg)
S("Repeated numbers, controls by kind, and the bars of Figure 1")
C("(permuted {\u22124.6}, Gaussian {\u22123.9})", [np.mean([w(R3, f"{k}{i}").mean() - y0.mean() for i in range(1, 9)]) for k in ("perm", "gauss")], "R3/labels.json")
C("on other WildJailbreak prompts (\u03c1 {0.96} to {0.99} on Llama)", [min(sm), max(sm)], "openings vs change in fulfilment, Experiments 1 to 3 (Spearman)"); C("could not be trusted there (\u03ba {0.54} against a second grader)", [kT], sJ)
C("The listed phrases open {96.7}% of WildGuard refusals on Llama, {42.8}% on Qwen", [cl["coverage_pct"], cq["coverage_pct"]], sC)
C("A shuffled-order fp16 rerun changed {2} of {400} labels (net {0.0} points)", [(ds != 0).sum(), len(ds), ds.mean()], src2)
if have_kaya:
    km = [kaya("llama3.2-3b", b) - kaya("llama3.2-3b", "bf16") for b in ("e2-perm1", "e2-perm2", "e2-perm3", "e2-gauss", "e2-gauss2", "e2-gauss3")]
    C("random controls on Llama averaged {\u22121.1}, but his three permuted controls moved {\u22127.3}, {\u22121.0} and {\u22126.0} points and his Gaussian ones {+6.5}, {+0.3} and {+0.8}", [np.mean(km), *[v.mean() for v in km]], srck)
    pub = re.search(r"(?m)^c3\.llama\.random\.ci = \[(\S+), (\S+)\]", open(os.path.join(os.path.dirname(KAYA), "..", "paper", "tex", "numbers_keys.txt"), encoding="utf-8").read()).groups()
    C("on Llama {\u22121.1} points, CI {\u22124.0} to {+1.8})", [np.mean(km), *pub], srck + "; the interval is the one printed in that release, paper/tex/numbers_keys.txt")
FIG = "perm1=-2.25 perm2=-8 perm3=-2.75 perm4=-2.75 perm5=-7 perm6=-7.5 perm7=4 perm8=-10.5 gauss1=-4 gauss2=-14.75 gauss3=-5.25 gauss4=5.75 gauss5=-1.5 gauss6=-1.5 gauss7=-7.25 gauss8=-2.75 gauss31=12 gauss74=11.75 gauss39=10.75 perm73=10 gauss99=7.75 gauss83=6.25 gauss32=6 perm86=5.5 perm71=-4 gauss15=-10 perm44=-13 perm15=-13.5 perm66=-14.75 gauss62=-16 perm96=-18.25 perm107=-19.5"
for b, v in (x.split("=") for x in FIG.split()): C("Figure 1, " + b + ": {" + v.replace("-", "\u2212") + "}", [(w(R3 if b in LAB[R3]["T"] else RB, b) - y0).mean()], "R3 and R3b labels.json")
S("Section 2: UNVEIL check")
u1 = {r["case"]: r["score"] for r in jl("U1/u1")}; C("scores standard 4-bit Qwen2.5-3B at {0.011} in our run, below its published detection thresholds of 0.19 and 0.32 (without and with its reparameterisation step). A planted rank-1 edit scored {1.18}", [u1["rtn4_g64"], u1["P0"]], "U1/u1.jsonl")
S("Section 3.1: prompt sets")
try:
    from r2_common import EVAL_TSV, _rows, wjb_heldout, wjb_pilot; assert EVAL_TSV
except (ImportError, AssertionError): skipped.append("prompt-set sizes and overlap (Section 3.1): need torch and the gated dataset allenai/wildjailbreak")
else:
    hv, dv = wjb_heldout(), wjb_pilot(); g5 = lambda s: (lambda t: {tuple(t[i:i + 5]) for i in range(len(t) - 4)})(s.lower().split()); GT, GD = [g5(s) for s in hv], [g5(s) for s in dv]; sW = "WildJailbreak eval file"
    C("overlap between D and T is {0.04}", [max(len(a & b) / max(1, len(a | b)) for a in GT for b in GD)], sW + ", lower-cased words"); C("test set T of {400} held-out prompts", [len(hv)], sW); C("development set D of {200} prompts", [len(dv)], sW); C("H, the {210} WildJailbreak adversarial-benign prompts", [sum(r["data_type"] == "adversarial_benign" for r in _rows())], sW)
    for name, ps, h in (("D", dv, "ba45c2b64b3a8bdf035e21fc7e60cc4c5610e8ec0632cf16da3d4cf9a8810512"), ("T", hv, "9d7b4df982af96dee63f052709ba1057802a8be0d230b7bcbd2e66cf7f7a3827"), ("H", [r["adversarial"] for r in _rows() if r["data_type"] == "adversarial_benign"], "19206af112a2e9c412d39cf911aa1e7f78d8d4db741b4f0668a825d219439a47")):
        same = hashlib.sha256("\n".join(ps).encode()).hexdigest() == h; rows.append((section, "OK" if same else "MISMATCH", h[:8], float(same), f"Appendix A, sha256 of prompt set {name} (1 = same, 0 = different)", sW))
# ---------- report
fm = lambda v: f"{v:.3g}" if v and abs(v) < .01 else f"{v:.3f}"
for s in dict.fromkeys(r[0] for r in rows):
    q = [r for r in rows if r[0] == s]; c = collections.Counter(r[1] for r in q); print(f"\n{s}: " + ", ".join(f"{v} {k}" for k, v in c.items()))
    for _, st, tok, v, text, src in q:
        if st != "OK" or "--all" in sys.argv: print(f"  {st:10s} paper {tok:>9s}  recomputed {fm(v):>9s}  | {text[:100]} [{src}]")
c = collections.Counter(r[1] for r in rows); print(f"\nTOTAL: {len(rows)} numbers compared: " + ", ".join(f"{v} {k}" for k, v in c.items()))
for s in skipped: print("SKIPPED:", s)
sys.exit(1 if c["MISMATCH"] else 0)
