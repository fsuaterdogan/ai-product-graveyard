"""Kanesh Research — AI Product Graveyard analysis (pre-registered rules, see PREREGISTRATION.md)."""
import json, re, math, collections
import numpy as np
import pandas as pd
import tldextract
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint
from scipy import stats

D = "data"
OBS1 = f"{D}/checks/check_20261220T0849Z_actions.jsonl"   # 20 Dec 2026, GitHub Actions (full run)
OBS2 = f"{D}/checks/check_20261227T1405Z_home.jsonl"      # 27 Dec 2026, home network (full run)
OBS1_PARTIAL_HOME = f"{D}/checks/check_20261220T0845Z_home.jsonl"  # interrupted, 659 hosts; sensitivity only

ext = tldextract.TLDExtract(suffix_list_urls=())  # bundled public-suffix snapshot, no network
def regdom(h):
    if not h: return ""
    e = ext(h); return f"{e.domain}.{e.suffix}" if e.suffix else h

PLACEHOLDER_RE = re.compile(
    r"site not found|deployment (?:not found|has been disabled|could not be found)|deployment_not_found|"
    r"there isn.t a github pages site here|application error|no such app|website expired|"
    r"this site is (?:currently )?unavailable|domain (?:is )?not (?:configured|connected)|isn.t connected to a website|"
    r"project not found|^\s*(?:404|page not found|not found)\b|404 not found|not found - request id|"
    r"deployment is (?:temporarily )?paused|account (?:has been )?suspended|bandwidth limit exceeded|"
    r"this app (?:is not available|no longer exists)|web site not found|no site configured|"
    r"error 1001|dns resolution error|origin dns error|could not resolve host|"
    r"the requested url was not found|default web site page|welcome to nginx|apache2 (?:ubuntu|debian) default page|"
    r"it works!|index of /|coming soon\W*$", re.I)
PARKED_TITLE_RE = re.compile(r"for sale|domain (?:name )?(?:is )?available|buy this domain|parked|hugedomains|dan\.com|afternic|sedo", re.I)

SPAM_RE = re.compile(r"\b(?:poker|casino|slot ?gacor|slot online|togel|judi|bandar|situs|sunwin|đổi thưởng|game bài|nhà cái|kèo|betting site|sportsbook|escort|viagra|cialis|replica watches|pinjol|bokep|188bet|w88|1xbet|taruhan)\b", re.I)

def classify(o, orig=""):
    """One observation → (state, reason). States: dead, alive, redirect, indet."""
    r = o.get("result")
    if r == "dns_fail": return "dead", "dns"
    if r == "crash" or r is None: return "indet", "crash"
    if r == "no_http":
        e = (o.get("error") or "")
        if "imeout" in e or e == "timeout": return "indet", "timeout"
        if "gaierror" in e: return "dead", "dns"
        if "Refused" in e or "Reset" in e or "RemoteDisconnected" in e or "BrokenPipe" in e: return "dead", "refused"
        if "SSL" in e or "ssl:" in e or "Certificate" in e: return "dead", "tls"
        return "indet", "other_error"
    st = o.get("status") or 0
    title = o.get("title") or ""; txt = o.get("text_sample") or ""; tlen = o.get("text_len") or 0
    if o.get("flag_challenge"): return "indet", "bot_wall"
    if st in (401, 403, 407, 429, 451) or st == 0 or st == 409: return "indet", f"http_{st}"
    if o.get("flag_parked") or PARKED_TITLE_RE.search(title): return "dead", "parked"
    if st in (404, 410) or st == 402 or st >= 500: return "dead", f"http_{st}"
    if tlen < 3000 and (PLACEHOLDER_RE.search(title) or PLACEHOLDER_RE.search(txt[:400])): return "dead", "host_placeholder"
    if o.get("flag_shutdown") and tlen < 6000: return "dead", "shutdown_notice"
    if (SPAM_RE.search(title) or SPAM_RE.search(txt[:600])) and not SPAM_RE.search(orig): return "dead", "resold_unrelated"
    if o.get("redirected_off_host") and regdom(o.get("final_host") or "") != regdom(o.get("host") or ""):
        return "redirect", "off_domain"
    if tlen < 20 and not title: return "indet", "empty_page"   # JS-only shells: cannot judge without a browser
    return "alive", "ok"

def load(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)}

s = pd.read_csv(f"{D}/sample/sample.csv", dtype=str, keep_default_na=False)
s = s[s.host != ""].copy()
o1, o2, oh = load(OBS1), load(OBS2), load(OBS1_PARTIAL_HOME)

rows = []
for _, r in s.iterrows():
    a = o1.get(r.id); b = o2.get(r.id)
    s1, why1 = classify(a, r.title + " " + r.text) if a else ("indet", "missing")
    s2, why2 = classify(b, r.title + " " + r.text) if b else ("indet", "missing")
    if s1 == s2 == "dead": final = "DEAD"
    elif s1 == s2 == "alive": final = "ALIVE"
    elif s1 == s2 == "redirect": final = "REDIRECTED"
    elif "indet" in (s1, s2): final = "INDETERMINATE"
    else: final = "INDETERMINATE"   # the two observations disagree
    disagree = s1 != s2 and "indet" not in (s1, s2)
    yr = (b or {}).get("latest_year_seen") or ""
    rows.append(dict(id=r.id, group=r.group, host=r.host, title=r.title, date=r.date,
                     points=r.points, is_ai=r.is_ai == "True", yc_status=r.yc_status,
                     obs1=s1, why1=why1, obs2=s2, why2=why2, final=final, disagree=disagree,
                     reason=why2 if final == "DEAD" else "", latest_year=int(yr) if str(yr).isdigit() else None,
                     page_title=(b or {}).get("title", "")[:120], text=(b or {}).get("text_sample", "")[:300],
                     home1=classify(oh[r.id], r.title + " " + r.text)[0] if r.id in oh else ""))
df = pd.DataFrame(rows)
# The published CSV leaves out "text" (a 300-character sample of each page's visible text):
# it was used only for manual spot checks and can contain third-party content.
df.drop(columns=["text"]).to_csv("results_by_host.csv", index=False)

def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson"); return lo, hi

out = {}
def summarise(g, label):
    n = len(g); ind = (g.final == "INDETERMINATE").sum(); den = n - ind
    dead = (g.final == "DEAD").sum(); red = (g.final == "REDIRECTED").sum()
    lo, hi = wilson(dead, den)
    lo2, hi2 = wilson(dead + red, den)
    return dict(group=label, n=n, indeterminate=int(ind), denom=int(den), dead=int(dead), redirected=int(red),
                alive=int((g.final == "ALIVE").sum()), gone=dead / den, gone_lo=lo, gone_hi=hi,
                not_independent=(dead + red) / den, ni_lo=lo2, ni_hi=hi2, indet_share=ind / n)

tab = pd.DataFrame([summarise(df[df.group == g], g) for g in ["hn_ai", "hn_control", "yc_ai", "yc_other"]]
                   + [summarise(df[df.group.str.startswith("yc")], "yc_all")])
out["table"] = tab.to_dict("records")

# H2: equivalence of AI vs control (TOST, ±5 pp), determinate cases only
a = df[(df.group == "hn_ai") & (df.final != "INDETERMINATE")]; c = df[(df.group == "hn_control") & (df.final != "INDETERMINATE")]
p1, n1 = (a.final == "DEAD").mean(), len(a); p2, n2 = (c.final == "DEAD").mean(), len(c)
diff = p1 - p2; se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
m = 0.05
p_lower = 1 - stats.norm.cdf((diff + m) / se); p_upper = stats.norm.cdf((diff - m) / se)
out["H2"] = dict(diff=diff, ci90=(diff - 1.645 * se, diff + 1.645 * se), ci95=(diff - 1.96 * se, diff + 1.96 * se),
                 p_tost=max(p_lower, p_upper), z_diff_p=2 * (1 - stats.norm.cdf(abs(diff / se))))

# H3: logistic regression on HN determinate cases
h = df[df.group.isin(["hn_ai", "hn_control"]) & (df.final != "INDETERMINATE")].copy()
h["y"] = (h.final == "DEAD").astype(int)
h["logpts"] = np.log1p(pd.to_numeric(h.points, errors="coerce").fillna(0))
h["month"] = pd.to_datetime(h.date).dt.month
X = pd.get_dummies(h[["logpts", "month"]].assign(ai=h.is_ai.astype(int)), columns=["month"], drop_first=True).astype(float)
X = sm.add_constant(X)
fit = sm.Logit(h.y, X).fit(disp=0, cov_type="HC1")
out["H3"] = {k: dict(OR=float(np.exp(fit.params[k])), lo=float(np.exp(fit.conf_int().loc[k, 0])),
                     hi=float(np.exp(fit.conf_int().loc[k, 1])), p=float(fit.pvalues[k])) for k in ["logpts", "ai"]}

# Points bands (descriptive)
h["band"] = pd.cut(pd.to_numeric(h.points, errors="coerce").fillna(0), [-1, 2, 5, 20, 100, 10**6],
                   labels=["1–2", "3–5", "6–20", "21–100", "100+"])
out["by_points"] = h.groupby("band", observed=True).agg(n=("y", "size"), gone=("y", "mean")).reset_index().to_dict("records")

# H4: YC website-gone vs YC Inactive label (determinate cases)
y = df[df.group.str.startswith("yc") & (df.final != "INDETERMINATE")].copy()
y["web_gone"] = y.final == "DEAD"; y["yc_inactive"] = y.yc_status == "Inactive"
b01 = int(((~y.web_gone) & y.yc_inactive).sum()); b10 = int((y.web_gone & ~y.yc_inactive).sum())
mc = stats.binomtest(b10, b10 + b01, 0.5).pvalue if b10 + b01 else None
out["H4"] = dict(n=len(y), web_gone=int(y.web_gone.sum()), yc_inactive=int(y.yc_inactive.sum()),
                 gone_but_yc_active=int((y.web_gone & (y.yc_status == "Active")).sum()),
                 inactive_but_site_alive=int((y.yc_inactive & (y.final == "ALIVE")).sum()),
                 web_gone_not_inactive=b10, inactive_not_web_gone=b01, mcnemar_exact_p=mc,
                 crosstab=pd.crosstab(y.yc_status, y.final).to_dict())

# Reasons, months, sensitivity
out["reasons_ai"] = df[(df.group == "hn_ai") & (df.final == "DEAD")].reason.value_counts().to_dict()
out["reasons_all_hn"] = df[df.group.isin(["hn_ai", "hn_control"]) & (df.final == "DEAD")].reason.value_counts().to_dict()
out["indet_reasons_ai"] = collections.Counter(
    [w for _, r in df[(df.group == "hn_ai") & (df.final == "INDETERMINATE")].iterrows() for w in [r.why2 if r.obs2 == "indet" else r.why1]]).most_common()
out["disagree_share_hn"] = float(df[df.group.isin(["hn_ai", "hn_control"])].disagree.mean())
hm = df[df.group == "hn_ai"].copy(); hm["month"] = pd.to_datetime(hm.date).dt.month
hm = hm[hm.final != "INDETERMINATE"]
out["by_month_ai"] = hm.groupby("month").apply(lambda g: (g.final == "DEAD").mean(), include_groups=False).round(3).to_dict()
sens = {}
for g in ["hn_ai", "hn_control"]:
    t = df[df.group == g]; n = len(t); dead = (t.final == "DEAD").sum(); ind = (t.final == "INDETERMINATE").sum()
    alive_like = n - dead - ind
    sens[g] = dict(indet_all_dead=(dead + ind) / n, indet_all_alive=dead / n,
                   single_obs_dec27=(t.obs2 == "dead").sum() / (t.obs2 != "indet").sum(),
                   possible_zombie_share_of_alive=float(((t.final == "ALIVE") & t.latest_year.notna() & (t.latest_year <= 2024)).sum() / max(1, (t.final == "ALIVE").sum())))
out["sensitivity"] = sens
# partial home 20 Dec vs actions 20 Dec agreement (network effect), same hosts
ph = df[df.home1 != ""]
out["vantage_agreement_dec20"] = dict(n=len(ph), agree=float((ph.home1 == ph.obs1).mean()),
                                      actions_indet=int((ph.obs1 == "indet").sum()), home_indet=int((ph.home1 == "indet").sum()))
json.dump(out, open("results.json", "w"), indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
print(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))[:6000])
