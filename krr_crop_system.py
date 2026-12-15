"""
Agriculture Crop Selection Rule System  (KRR-A23)
Course : Knowledge Representation and Reasoning (KRR)

Knowledge representation : facts (dictionary of observations) + IF-THEN rules
Inference                : forward chaining, highest-priority-first conflict
                           resolution, each rule fires at most once per fact set
                           (repeated-fact / loop prevention)
Knowledge source         : crop profiles derived from the Kaggle Crop
                           Recommendation Dataset (5th-95th percentile ranges)
Output                   : ranked shortlist with reasons, unsuitable conditions,
                           warnings and a full rule-firing trace

Usage
    python krr_crop_system.py --tests        run the 13 test cases
    python krr_crop_system.py --demo         run one worked example with trace
    python krr_crop_system.py                interactive mode
    (add  --data path/to/Crop_recommendation.csv  if the CSV is elsewhere)
"""
import argparse
import sys
import pandas as pd

# --------------------------------------------------------------------------
# 1. CONFIGURATION (knowledge-engineering decisions)
# --------------------------------------------------------------------------
DATA_FILE = "Crop_recommendation.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CRITICAL = ["temperature", "rainfall", "ph"]            # a hard failure rejects the crop
WEIGHTS = {"temperature": 3, "rainfall": 3, "ph": 3,    # rule priority via weight
           "humidity": 2, "N": 1, "P": 1, "K": 1}
SEASON_WEIGHT = 2
MARGIN_RATIO = 0.10      # tolerance = 10% of the crop's range width ...
MARGIN_SPAN = 0.05       # ... or 5% of the dataset span, whichever is larger
MIN_PERCENT = 60.0       # below this a crop is "weak" and not recommended
SEASON_NAMES = ["Kharif", "Rabi", "Zaid"]

# physical validity limits used by the input-validation rule
LIMITS = {"N": (0, 300), "P": (0, 300), "K": (0, 300), "temperature": (-10, 60),
          "humidity": (0, 100), "ph": (0, 14), "rainfall": (0, 1000)}

# Student-created, simplified season table (the dataset has no season column).
# "All" = perennial / not strongly season-bound.
SEASONS = {
    "rice": ["Kharif"], "maize": ["Kharif", "Zaid"], "cotton": ["Kharif"],
    "jute": ["Kharif"], "pigeonpeas": ["Kharif"], "mothbeans": ["Kharif"],
    "mungbean": ["Kharif", "Zaid"], "blackgram": ["Kharif", "Zaid"],
    "kidneybeans": ["Kharif", "Rabi"], "chickpea": ["Rabi"], "lentil": ["Rabi"],
    "watermelon": ["Zaid"], "muskmelon": ["Zaid"],
    "banana": ["All"], "mango": ["All"], "grapes": ["All"], "pomegranate": ["All"],
    "orange": ["All"], "papaya": ["All"], "coconut": ["All"], "coffee": ["All"],
    "apple": ["All"],
}


# --------------------------------------------------------------------------
# 2. DATASET PREPARATION  ->  crop profiles (knowledge base)
# --------------------------------------------------------------------------
def load_knowledge(path):
    df = pd.read_csv(path)
    df = df.dropna().drop_duplicates()
    q = df.groupby("label")[FEATURES].quantile([0.05, 0.95])
    profiles = {c: {f: (float(q.loc[(c, 0.05), f]), float(q.loc[(c, 0.95), f]))
                    for f in FEATURES} for c in df["label"].unique()}
    spans = {f: float(df[f].max() - df[f].min()) for f in FEATURES}
    return df, profiles, spans


# --------------------------------------------------------------------------
# 3. RULE REPRESENTATION
# --------------------------------------------------------------------------
class Rule:
    def __init__(self, rid, name, priority, cond, act):
        self.rid, self.name, self.priority, self.cond, self.act = rid, name, priority, cond, act


def missing(F):
    return [f for f in FEATURES if F.get(f) is None or F[f] != F[f]]


def invalid(F):
    return [f for f in FEATURES if F.get(f) is not None and F[f] == F[f]
            and not (LIMITS[f][0] <= F[f] <= LIMITS[f][1])]


def valid(F):
    return F.get("status") == "VALID"


# ---- Group A : input validation (R01-R03) -------------------------------
def r01_c(F): return "status" not in F and bool(missing(F))
def r01_a(F, ctx):
    F["status"] = "INCOMPLETE"
    return f"missing required inputs {missing(F)} -> cannot reason, status INCOMPLETE"

def r02_c(F): return "status" not in F and not missing(F) and bool(invalid(F))
def r02_a(F, ctx):
    F["status"] = "INVALID"
    return f"impossible values for {invalid(F)} -> status INVALID"

def r03_c(F): return "status" not in F and not missing(F) and not invalid(F)
def r03_a(F, ctx):
    F["status"] = "VALID"
    return "all required inputs present and physically valid -> status VALID"


# ---- Group B : categorisation / derived facts (R04-R08) -----------------
def r04_c(F): return valid(F) and "rainfall_level" not in F
def r04_a(F, ctx):
    v = F["rainfall"]
    F["rainfall_level"] = "low" if v < 60 else "medium" if v <= 150 else "high"
    return f"rainfall {v} mm -> rainfall_level = {F['rainfall_level']}"

def r05_c(F): return valid(F) and "temp_level" not in F
def r05_a(F, ctx):
    v = F["temperature"]
    F["temp_level"] = "cool" if v < 20 else "moderate" if v <= 30 else "hot"
    return f"temperature {v} C -> temp_level = {F['temp_level']}"

def r06_c(F): return valid(F) and "ph_level" not in F
def r06_a(F, ctx):
    v = F["ph"]
    F["ph_level"] = "acidic" if v < 6 else "neutral" if v <= 7.5 else "alkaline"
    return f"pH {v} -> ph_level = {F['ph_level']}"

def r07_c(F): return valid(F) and "humidity_level" not in F
def r07_a(F, ctx):
    v = F["humidity"]
    F["humidity_level"] = "dry" if v < 40 else "moderate" if v <= 70 else "humid"
    return f"humidity {v}% -> humidity_level = {F['humidity_level']}"

def r08_c(F): return valid(F) and "npk_level" not in F
def r08_a(F, ctx):
    F["npk_level"] = {"N": "low" if F["N"] < 40 else "medium" if F["N"] <= 80 else "high",
                      "P": "low" if F["P"] < 40 else "medium" if F["P"] <= 80 else "high",
                      "K": "low" if F["K"] < 40 else "medium" if F["K"] <= 100 else "high"}
    return f"nutrient levels -> {F['npk_level']}"


# ---- Group C : soil warnings / unsuitable conditions (R09-R10) ----------
def r09_c(F): return valid(F) and F["ph"] < 4.5 and "acid_warn" not in F
def r09_a(F, ctx):
    F["acid_warn"] = True
    ctx["warnings"].append("Soil is very acidic (pH < 4.5): most crops will struggle; liming is advised.")
    return "pH below 4.5 -> WARNING very acidic soil"

def r10_c(F): return valid(F) and F["ph"] > 8.5 and "alk_warn" not in F
def r10_a(F, ctx):
    F["alk_warn"] = True
    ctx["warnings"].append("Soil is strongly alkaline (pH > 8.5): most crops will struggle; sulphur/gypsum is advised.")
    return "pH above 8.5 -> WARNING strongly alkaline soil"


# ---- Group D : context facts and exceptions (R11-R13) -------------------
def r11_c(F): return valid(F) and F.get("season") not in SEASON_NAMES and "no_season" not in F
def r11_a(F, ctx):
    F["no_season"] = True
    ctx["notes"].append("Season not given or not recognised: the season rule is skipped, so confidence is lower.")
    return "season missing/unrecognised -> season rule will be skipped"

def r12_c(F): return valid(F) and bool(F.get("irrigation")) and "irrigation_relax" not in F
def r12_a(F, ctx):
    F["irrigation_relax"] = True
    ctx["notes"].append("EXCEPTION: irrigation available, so a rainfall shortage no longer rejects a crop (half credit).")
    return "irrigation available -> rainfall-shortage exception ENABLED"

def r13_c(F): return valid(F) and "fert_note" not in F and "npk_level" in F
def r13_a(F, ctx):
    F["fert_note"] = True
    low = [k for k, v in F["npk_level"].items() if v == "low"]
    if low:
        ctx["notes"].append(f"EXCEPTION: low {', '.join(low)} can be corrected with fertiliser, so it never rejects a crop on its own.")
    return f"low nutrients {low or 'none'} -> fertiliser exception noted"


GLOBAL_RULES = [
    Rule("R01", "Missing input check", 100, r01_c, r01_a),
    Rule("R02", "Invalid value check", 99, r02_c, r02_a),
    Rule("R03", "Input accepted", 98, r03_c, r03_a),
    Rule("R04", "Categorise rainfall", 90, r04_c, r04_a),
    Rule("R05", "Categorise temperature", 90, r05_c, r05_a),
    Rule("R06", "Categorise pH", 90, r06_c, r06_a),
    Rule("R07", "Categorise humidity", 90, r07_c, r07_a),
    Rule("R08", "Categorise N-P-K", 90, r08_c, r08_a),
    Rule("R09", "Very acidic soil warning", 80, r09_c, r09_a),
    Rule("R10", "Strongly alkaline soil warning", 80, r10_c, r10_a),
    Rule("R11", "Season unknown", 70, r11_c, r11_a),
    Rule("R12", "Exception: irrigation available", 70, r12_c, r12_a),
    Rule("R13", "Exception: fertiliser-correctable nutrients", 60, r13_c, r13_a),
]


# --------------------------------------------------------------------------
# 4. FORWARD-CHAINING ENGINE (global facts)
# --------------------------------------------------------------------------
def run_global(F):
    ctx = {"trace": [], "warnings": [], "notes": [], "fired": set()}
    while True:
        applicable = [r for r in GLOBAL_RULES if r.rid not in ctx["fired"] and r.cond(F)]
        if not applicable:
            break
        r = max(applicable, key=lambda x: x.priority)      # conflict resolution: priority
        ctx["fired"].add(r.rid)                            # loop / repeated-fact prevention
        ctx["trace"].append(f"[{r.rid}] {r.name}: {r.act(F, ctx)}")
    return ctx


# --------------------------------------------------------------------------
# 5. CROP-EVALUATION RULES (applied to every crop, priority order)
# --------------------------------------------------------------------------
def rng(prof, crop, f): return prof[crop][f]


def margin(prof, spans, crop, f):
    lo, hi = rng(prof, crop, f)
    return max(MARGIN_RATIO * (hi - lo), MARGIN_SPAN * spans[f])


def r14(F, crop, prof, spans, ev):                         # classify every factor
    for f in FEATURES:
        lo, hi = rng(prof, crop, f)
        m, v = margin(prof, spans, crop, f), F[f]
        ev["cls"][f] = ("in" if lo <= v <= hi else
                        "marginal" if lo - m <= v < lo or hi < v <= hi + m else
                        "below" if v < lo else "above")
    ev["trace"].append("R14: classified all factors against the crop profile")


def r15(F, crop, prof, spans, ev):                         # exception: irrigation
    if F.get("irrigation_relax") and ev["cls"]["rainfall"] == "below":
        ev["cls"]["rainfall"] = "marginal_irrigated"
        ev["trace"].append("R15: EXCEPTION irrigation -> rainfall shortage treated as marginal")


def r16(F, crop, prof, spans, ev):                         # critical factor in range
    for f in CRITICAL:
        if ev["cls"][f] == "in":
            lo, hi = rng(prof, crop, f)
            ev["score"] += WEIGHTS[f]; ev["crit_ok"] += 1
            ev["trace"].append(f"R16: {f}={F[f]} inside [{lo:.1f}, {hi:.1f}] -> +{WEIGHTS[f]}")


def r17(F, crop, prof, spans, ev):                         # critical factor marginal
    for f in CRITICAL:
        if ev["cls"][f] in ("marginal", "marginal_irrigated"):
            lo, hi = rng(prof, crop, f)
            ev["score"] += WEIGHTS[f] / 2
            why = " (irrigation exception)" if ev["cls"][f] == "marginal_irrigated" else ""
            ev["trace"].append(f"R17: {f}={F[f]} marginal vs [{lo:.1f}, {hi:.1f}]{why} -> +{WEIGHTS[f] / 2}")
            ev["soft"].append(f"{f} {F[f]} is borderline (ideal {lo:.1f}-{hi:.1f})")


def r18(F, crop, prof, spans, ev):                         # critical factor out of range -> reject
    for f in CRITICAL:
        if ev["cls"][f] in ("below", "above"):
            lo, hi = rng(prof, crop, f)
            word = "too low" if ev["cls"][f] == "below" else "too high"
            ev["rejected"] = True
            ev["blockers"].append(f)
            ev["reasons"].append(f"{f} {F[f]} is {word} (needs {lo:.1f}-{hi:.1f})")
            ev["trace"].append(f"R18: {f}={F[f]} {word} vs [{lo:.1f}, {hi:.1f}] -> REJECT")


def r19(F, crop, prof, spans, ev):                         # supporting factors in/near range
    for f in ["humidity", "N", "P", "K"]:
        lo, hi = rng(prof, crop, f)
        if ev["cls"][f] == "in":
            ev["score"] += WEIGHTS[f]
            ev["trace"].append(f"R19: {f}={F[f]} inside [{lo:.1f}, {hi:.1f}] -> +{WEIGHTS[f]}")
        elif ev["cls"][f] == "marginal":
            ev["score"] += WEIGHTS[f] / 2
            ev["trace"].append(f"R19: {f}={F[f]} marginal -> +{WEIGHTS[f] / 2}")


def r20(F, crop, prof, spans, ev):                         # supporting factor out of range -> soft penalty
    for f in ["humidity", "N", "P", "K"]:
        if ev["cls"][f] in ("below", "above"):
            lo, hi = rng(prof, crop, f)
            word = "low" if ev["cls"][f] == "below" else "high"
            ev["soft"].append(f"{f} {F[f]} is {word} (ideal {lo:.1f}-{hi:.1f})")
            ev["blockers_soft"].append(f)
            ev["trace"].append(f"R20: {f}={F[f]} {word} vs [{lo:.1f}, {hi:.1f}] -> +0 (soft penalty)")


def r21(F, crop, prof, spans, ev):                         # season rule
    if F.get("no_season"):
        return
    ok = SEASONS[crop]
    if "All" in ok or F["season"] in ok:
        ev["score"] += SEASON_WEIGHT
        ev["trace"].append(f"R21: season {F['season']} suits {crop} ({'/'.join(ok)}) -> +{SEASON_WEIGHT}")
    else:
        ev["soft"].append(f"{crop} is normally grown in {'/'.join(ok)}, not {F['season']}")
        ev["trace"].append(f"R21: season {F['season']} not in {ok} -> +0")


def r22(F, crop, prof, spans, ev):                         # exception: fertiliser-correctable
    for f in ["N", "P", "K"]:
        if ev["cls"][f] == "below":
            ev["advice"].append(f"Add {f} fertiliser (soil {f} below the {crop} range)")
            ev["trace"].append(f"R22: EXCEPTION {f} shortage is fertiliser-correctable -> advice only")


def r23(F, crop, prof, spans, ev):                         # final score & decision
    ev["max"] = sum(WEIGHTS.values()) + (0 if F.get("no_season") else SEASON_WEIGHT)
    ev["pct"] = round(100 * ev["score"] / ev["max"], 1)
    ev["trace"].append(f"R23: score {ev['score']}/{ev['max']} = {ev['pct']}%"
                       + (" -> REJECTED (critical failure)" if ev["rejected"] else
                          " -> weak match" if ev["pct"] < MIN_PERCENT else " -> eligible"))


CROP_RULES = [("R14", 100, r14), ("R15", 95, r15), ("R16", 90, r16), ("R17", 90, r17),
              ("R18", 90, r18), ("R19", 70, r19), ("R20", 70, r20), ("R21", 60, r21),
              ("R22", 50, r22), ("R23", 10, r23)]


def evaluate_crop(crop, F, prof, spans):
    ev = {"crop": crop, "score": 0.0, "max": 0.0, "pct": 0.0, "crit_ok": 0, "rejected": False,
          "cls": {}, "reasons": [], "soft": [], "advice": [], "blockers": [],
          "blockers_soft": [], "trace": []}
    for _, _, fn in sorted(CROP_RULES, key=lambda x: -x[1]):
        fn(F, crop, prof, spans, ev)
    return ev


# --------------------------------------------------------------------------
# 6. RECOMMENDATION (ranking rule R24)
# --------------------------------------------------------------------------
def recommend(facts, prof, spans):
    F = dict(facts)
    F.setdefault("season", None)
    F.setdefault("irrigation", False)
    if isinstance(F["season"], str):
        F["season"] = F["season"].strip().title()
    ctx = run_global(F)
    res = {"facts": F, "ctx": ctx, "status": F["status"], "shortlist": [], "weak": [],
           "rejected": [], "advisory": None}
    if F["status"] != "VALID":
        return res
    for crop in prof:
        ev = evaluate_crop(crop, F, prof, spans)
        (res["rejected"] if ev["rejected"] else
         res["weak"] if ev["pct"] < MIN_PERCENT else res["shortlist"]).append(ev)
    res["shortlist"].sort(key=lambda e: (-e["pct"], -e["crit_ok"], e["crop"]))
    if not res["shortlist"]:
        res["advisory"] = ("R24: no crop passes all critical conditions. Improve the soil/water "
                           "conditions (pH correction, irrigation) or consult an agronomist.")
    return res


def top(res):
    return res["shortlist"][0]["crop"] if res["shortlist"] else None


# --------------------------------------------------------------------------
# 7. OUTPUT
# --------------------------------------------------------------------------
def show(res, n_list=5, n_explain=2, full_trace=True):
    print("=" * 78)
    F = res["facts"]
    print("INPUT FACTS :", {k: F.get(k) for k in FEATURES + ["season", "irrigation"]})
    print("STATUS      :", res["status"])
    if full_trace:
        print("\n-- Rule-firing trace (forward chaining) --")
        for line in res["ctx"]["trace"]:
            print(" ", line)
    for w in res["ctx"]["warnings"]:
        print("  WARNING:", w)
    for n in res["ctx"]["notes"]:
        print("  NOTE   :", n)
    if res["status"] != "VALID":
        print("\nNo recommendation produced.")
        return
    print(f"\n-- Ranked shortlist (top {n_list} of {len(res['shortlist'])}) --")
    if not res["shortlist"]:
        print("  (none)")
        print(" ", res["advisory"])
    for i, e in enumerate(res["shortlist"][:n_list], 1):
        print(f"  {i}. {e['crop']:<12} score {e['pct']:>5}%   critical matches {e['crit_ok']}/3")
    for e in res["shortlist"][:n_explain]:
        print(f"\n  Why {e['crop']}?")
        for t in e["trace"]:
            print("     ", t)
        for s in e["soft"]:
            print("      caution:", s)
        for a in e["advice"]:
            print("      advice :", a)
    print(f"\n-- Rejected crops: {len(res['rejected'])} | weak matches: {len(res['weak'])} --")
    counts = {}
    for e in res["rejected"]:
        for b in e["blockers"]:
            counts[b] = counts.get(b, 0) + 1
    if counts:
        print("  Unsuitable conditions (crops blocked by each factor):",
              dict(sorted(counts.items(), key=lambda x: -x[1])))
    for e in res["rejected"][:3]:
        print(f"  x {e['crop']:<12}", "; ".join(e["reasons"]))


# --------------------------------------------------------------------------
# 8. TEST CASES (13)
# --------------------------------------------------------------------------
RICE = dict(N=80, P=47, K=40, temperature=23, humidity=82, ph=6.4, rainfall=210, season="Kharif")

TESTS = [
    ("T01 Ideal rice conditions", RICE,
     lambda r: top(r) == "rice", "top-1 is rice"),
    ("T02 Ideal chickpea (cool, dry, Rabi)",
     dict(N=40, P=67, K=80, temperature=19, humidity=17, ph=7.3, rainfall=80, season="Rabi"),
     lambda r: top(r) == "chickpea", "top-1 is chickpea"),
    ("T03 Ideal muskmelon (Zaid)",
     dict(N=100, P=17, K=50, temperature=28, humidity=92, ph=6.4, rainfall=25, season="Zaid"),
     lambda r: top(r) == "muskmelon", "top-1 is muskmelon"),
    ("T04 Ideal apple (high P and K)",
     dict(N=20, P=134, K=200, temperature=22.5, humidity=92, ph=5.9, rainfall=113, season="Rabi"),
     lambda r: top(r) == "apple", "top-1 is apple"),
    ("T05 Ideal coconut (humid, high rain)",
     dict(N=20, P=18, K=30, temperature=27, humidity=95, ph=6.0, rainfall=170, season="Kharif"),
     lambda r: top(r) == "coconut", "top-1 is coconut"),
    ("T06 Missing input (rainfall absent)",
     dict(N=80, P=47, K=40, temperature=23, humidity=82, ph=6.4, season="Kharif"),
     lambda r: r["status"] == "INCOMPLETE" and not r["shortlist"], "status INCOMPLETE, no ranking"),
    ("T07 Invalid value (pH = 15)", dict(RICE, ph=15),
     lambda r: r["status"] == "INVALID", "status INVALID"),
    ("T08 Boundary value (rainfall exactly at rice lower limit)", None,   # filled at runtime
     lambda r: "rice" in [e["crop"] for e in r["shortlist"]], "rice still shortlisted"),
    ("T09 Very acidic soil (pH 3.8)",
     dict(N=20, P=48, K=20, temperature=28, humidity=52, ph=3.8, rainfall=50, season="Kharif"),
     lambda r: any("acidic" in w for w in r["ctx"]["warnings"]) and top(r) == "mothbeans",
     "acidity warning + mothbeans (acid-tolerant range) top-1"),
    ("T10 Exception OFF: dry rain 40 mm, no irrigation", dict(RICE, rainfall=40),
     lambda r: "rice" in [e["crop"] for e in r["rejected"]], "rice rejected (rainfall too low)"),
    ("T11 Exception ON: same input with irrigation", dict(RICE, rainfall=40, irrigation=True),
     lambda r: "rice" not in [e["crop"] for e in r["rejected"]], "rice no longer rejected"),
    ("T12 Extreme hot/dry/acidic conflict",
     dict(N=0, P=5, K=5, temperature=42, humidity=15, ph=4.0, rainfall=20),
     lambda r: not r["shortlist"] and r["advisory"] is not None, "no crop + advisory (R24)"),
    ("T13 Missing season + low nitrogen (fertiliser exception)",
     dict(RICE, N=10, season=None),
     lambda r: "rice" in [e["crop"] for e in r["shortlist"]] and r["facts"].get("no_season"),
     "rice still shortlisted, season rule skipped"),
]


def run_tests(prof, spans):
    TESTS[7] = (TESTS[7][0], dict(RICE, rainfall=round(prof["rice"]["rainfall"][0], 4)),
                TESTS[7][2], TESTS[7][3])
    rows, passed = [], 0
    for name, facts, check, expected in TESTS:
        res = recommend(facts, prof, spans)
        ok = bool(check(res))
        passed += ok
        rows.append({"test": name, "expected": expected, "status": res["status"],
                     "top_crop": top(res) or "-", "shortlist_size": len(res["shortlist"]),
                     "rejected": len(res["rejected"]), "result": "PASS" if ok else "FAIL"})
        print(f"{'PASS' if ok else 'FAIL'} | {name:<58} | status={res['status']:<10} "
              f"top={top(res) or '-':<11} | expect: {expected}")
    print(f"\n{passed}/{len(TESTS)} tests passed")
    pd.DataFrame(rows).to_csv("test_results.csv", index=False)
    print("Saved test_results.csv")
    return passed == len(TESTS)


# --------------------------------------------------------------------------
# 9. INTERACTIVE MODE
# --------------------------------------------------------------------------
def interactive(prof, spans):
    print("Enter conditions (press Enter to leave a value blank).")
    facts = {}
    for f in FEATURES:
        s = input(f"  {f}: ").strip()
        facts[f] = float(s) if s else None
    facts["season"] = input("  season (Kharif/Rabi/Zaid): ").strip() or None
    facts["irrigation"] = input("  irrigation available? (y/n): ").strip().lower() == "y"
    show(recommend(facts, prof, spans))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_FILE)
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    df, prof, spans = load_knowledge(a.data)
    print(f"Loaded {len(df)} records, {len(prof)} crop profiles.")
    pd.DataFrame({c: {f"{f}_{k}": round(v, 2) for f in FEATURES
                      for k, v in zip(("min", "max"), prof[c][f])} for c in prof}).T \
        .to_csv("crop_profiles.csv")
    if a.tests:
        sys.exit(0 if run_tests(prof, spans) else 1)
    if a.demo:
        show(recommend(RICE, prof, spans))
    else:
        interactive(prof, spans)


if __name__ == "__main__":
    main()
