"""Label population axes for the recommendations in candidate target pairs.

A general-adult tag can group targets that differ by disease context,
care phase, or measurement basis. Claude Sonnet 5 labels six axes for
each distinct target side so the interval comparison can check whether
the populations match.

The axes are disease_context[], risk_tier, age_band, state[], care_phase,
and measurement_basis. The script reads output/phase0_adjudicated.json,
caches the labels by side_key in output/population_axes.json, and prints
a classification such as CONTRADICTS for each pair.

    python population_axes.py
"""
from __future__ import annotations
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
# thin client wrapper around the vendor SDK; reads its key from the environment
from llm_backends import make_backend

OUT = "output/population_axes.json"
ADJ = "output/phase0_adjudicated.json"

AXIS_SCHEMA = {
    "type": "object",
    "properties": {
        "disease_context": {"type": "array", "items": {"type": "string",
            "enum": ["diabetes","ckd","ascvd_established","hf","hypertension_only","dyslipidaemia_only","general"]}},
        "risk_tier": {"type": "string", "enum": ["low","moderate","high","very_high","unspecified"]},
        "age_band": {"type": "string", "enum": ["paediatric","adult","elderly","unspecified"]},
        "state": {"type": "array", "items": {"type": "string",
            "enum": ["pregnancy","dialysis","frailty","none"]}},
        "care_phase": {"type": "string", "enum": ["acute","chronic","secondary_prevention","unspecified"]},
        "measurement_basis": {"type": "string", "enum": ["standardized_office","routine_office","unspecified"]},
        "reasoning": {"type": "string"},
    },
    "required": ["disease_context","risk_tier","age_band","state","care_phase","measurement_basis"],
}

PROMPT = """You are structuring the POPULATION a clinical-guideline recommendation was written for.
Read the recommendation and fill six independent axes. Judge ONLY the population the target applies
to — not the patient in front of you. If the text does not state an axis, use "unspecified"/"general"/
"none". Do not infer a risk tier or measurement method that is not stated or strongly implied.

AXES
- disease_context : the disease group(s) the target is set for (diabetes, ckd, ascvd_established, hf,
  hypertension_only, dyslipidaemia_only, or general). A target inside a diabetes guideline for its
  general diabetic population is "diabetes". Multiple allowed.
- risk_tier       : low / moderate / high / very_high / unspecified. very_high and high are DISJOINT
  tiers, not nested. Only set if the text names a risk stratum.
- age_band        : paediatric / adult / elderly / unspecified (elderly = explicitly >=65 or "older").
- state           : pregnancy / dialysis / frailty / none (special physiologic states).
- care_phase      : acute (acute event / hospital management) / chronic (ongoing) /
  secondary_prevention (after an established event, ongoing prevention) / unspecified.
- measurement_basis: standardized_office (automated/unattended/SPRINT-style) / routine_office /
  unspecified. Only set standardized_office if the guideline predicates the target on it.

RECOMMENDATION
  Source: {org} {year} — parameter {param}
  Stated population: {pop}
  Text: {text}

Return the six axes.
"""

def render(side, param):
    return PROMPT.format(org=side.get("org"), year=side.get("year",""), param=param,
                         pop=(side.get("population") or "(none stated)"),
                         text=" ".join(str(side.get("text","")).split())[:700])

def side_key(side, param):
    return f"{side.get('org')}|{param}|{side.get('value')}|{str(side.get('population',''))[:40]}"

def load_sides():
    d = json.load(open(ADJ))
    sides = {}
    for r in d["results"]:
        for k in ("a","b"):
            s = r[k]
            sides[side_key(s, r["param"])] = (s, r["param"])
    return d["results"], sides

def extract_all(sides, backend, workers=6):
    cache = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [(k, s, p) for k, (s, p) in sides.items() if k not in cache]
    print(f"  axes cached={len(cache)}  to-extract={len(todo)}", flush=True)
    def one(item):
        k, s, p = item
        try:
            ax = backend.generate(render(s, p), AXIS_SCHEMA)
            ax.pop("reasoning", None)
            return k, ax
        except Exception as e:
            return k, {"error": f"{type(e).__name__}:{e}"}
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, fut in enumerate(as_completed([ex.submit(one, it) for it in todo]), 1):
                k, ax = fut.result()
                cache[k] = ax
                if i % 5 == 0 or i == len(todo):
                    json.dump(cache, open(OUT, "w"), indent=2)
                    print(f"    extracted {i}/{len(todo)}", flush=True)
        json.dump(cache, open(OUT, "w"), indent=2)
    return cache

# ---- interval logic ----
LDL_CONV = 38.67; NEG=-1e9; POS=1e9
EQ_TOL = {"LDL_C":3.0,"HbA1c":0.1,"SBP":2.0,"BP":2.0}
def first_float(s):
    m=re.search(r"\d+\.?\d*",str(s)); return float(m.group()) if m else None
def to_canon(param,value,unit):
    v=str(value); unit=(unit or "").lower()
    rng=re.match(r"^\s*(\d+\.?\d*)\s*-\s*(\d+\.?\d*)",v); is_range=bool(rng)
    def conv(x): return x*LDL_CONV if (param=="LDL_C" and "mmol" in unit) else x
    if param in ("BP","SBP") and not is_range:
        if "/" in v: return ("BPSLASH", conv(float(re.match(r"^\s*(\d+\.?\d*)",v).group(1))))
        m=re.match(r"^\s*(\d+\.?\d*)",v); return conv(float(m.group(1))) if m else None
    if is_range: return (conv(float(rng.group(1))), conv(float(rng.group(2))))
    x=first_float(v); return conv(x) if x is not None else None
def interval(param,comp,value,unit):
    c=str(comp); can=to_canon(param,value,unit)
    if can is None: return None,None,"unparseable"
    # a BP written 'x/y' carrying comparator 'range' is malformed -> unparseable
    if isinstance(can,tuple) and can[0]=="BPSLASH":
        if c=="range": return None,None,"malformed_range_slash"
        x=can[1]
        if c in ("<","<="): return NEG,x,""
        if c==">=": return x,POS,"artifact_ge"
        return None,None,f"comp:{c}"
    if c=="range":
        lo,hi = can if isinstance(can,tuple) else (can,can); return lo,hi,""
    x = can if not isinstance(can,tuple) else can[0]
    if c in ("<","<="): return NEG,x,""
    if c==">=": return x,POS,"artifact_ge"
    if c in ("approx","none"): return None,None,c
    return None,None,f"comp:{c}"
def disjoint(a,b): return a[1]<=b[0] or b[1]<=a[0]
def nested(a,b):
    return (b[0]-1e-6<=a[0] and a[1]<=b[1]+1e-6) or (a[0]-1e-6<=b[0] and b[1]<=a[1]+1e-6)

def norm_axes(ax):
    if not ax or "error" in ax: return None
    dc=set(ax.get("disease_context") or []) or {"general"}
    st=set(ax.get("state") or []) or {"none"}
    return (frozenset(dc), ax.get("risk_tier","unspecified"), ax.get("age_band","unspecified"),
            frozenset(st), ax.get("care_phase","unspecified"), ax.get("measurement_basis","unspecified"))

def same_pop_struct(axa, axb):
    a=norm_axes(axa); b=norm_axes(axb)
    if a is None or b is None: return None
    return a==b

def classify(r, cache):
    A,B=r["a"],r["b"]; p=r["param"]
    ia=interval(p,A.get("comparator"),A.get("value"),A.get("unit"))
    ib=interval(p,B.get("comparator"),B.get("value"),B.get("unit"))
    if ia[2] or ib[2]:
        notes={ia[2],ib[2]}-{""}
        if "artifact_ge" in notes: return "ARTIFACT_>=",""
        if "malformed_range_slash" in notes: return "MALFORMED",""
        return "UNPARSEABLE",";".join(sorted(notes))
    IA,IB=(ia[0],ia[1]),(ib[0],ib[1])
    axa=cache.get(side_key(A,p)); axb=cache.get(side_key(B,p))
    sp=same_pop_struct(axa,axb)
    tol=EQ_TOL.get(p,1.0)
    if abs(IA[0]-IB[0])<=tol and abs(IA[1]-IB[1])<=tol: rel="EQUIVALENT"
    elif disjoint(IA,IB): rel="DISJOINT"
    elif nested(IA,IB): rel="NESTED"
    else: rel="OVERLAP"
    if sp is None: return "AXES_MISSING",rel
    if not sp: return "POPULATION_DIFFERS",rel
    if A.get("org")==B.get("org"): return "SAME_BODY",rel
    if rel=="EQUIVALENT": return "EQUIVALENT_TO",rel
    if rel=="DISJOINT": return "CONTRADICTS",rel
    return "DIVERGENT_STRINGENCY",rel

def main():
    load_dotenv(".env")
    results, sides = load_sides()
    backend = make_backend("claude", claude_model="claude-sonnet-5", cwd=".")
    cache = extract_all(sides, backend)

    # classify every pair under the structured same-population gate
    from collections import Counter, defaultdict
    new = Counter(); moved = defaultdict(list)
    per_pair = []
    for r in results:
        lab, rel = classify(r, cache)
        new[lab]+=1
        per_pair.append((r, lab, rel))
    print("\n"+"="*80)
    print("STRUCTURED-POPULATION classification of the candidate pairs")
    print("="*80)
    for k,n in new.most_common(): print(f"  {k:22s} {n:3d}")
    print(f"  {'TOTAL':22s} {sum(new.values()):3d}")

    print("\n--- CONTRADICTS (disjoint AND structurally same population) ---")
    surv=[(r,rel) for r,lab,rel in per_pair if lab=="CONTRADICTS"]
    for r,rel in surv:
        a,b=r["a"],r["b"]
        ka,kb=side_key(a,r["param"]),side_key(b,r["param"])
        print(f"\n[{r['param']}] adjudicator={r['verdict']}")
        print(f"   A {a.get('org')}:{a.get('comparator')}{a.get('value')}{a.get('unit')}  axes={norm_axes(cache.get(ka))}")
        print(f"   B {b.get('org')}:{b.get('comparator')}{b.get('value')}{b.get('unit')}  axes={norm_axes(cache.get(kb))}")
    if not surv: print("   (none)")

    print(f"\n--- DIVERGENT_STRINGENCY: {new['DIVERGENT_STRINGENCY']} ---")
    seen=set()
    for r,lab,rel in per_pair:
        if lab!="DIVERGENT_STRINGENCY": continue
        a,b=r["a"],r["b"]
        key=(r["param"],a.get("org"),str(a.get("value")),b.get("org"),str(b.get("value")))
        if key in seen: continue
        seen.add(key)
        if len(seen)<=15:
            print(f"  [{r['param']:6s}] {a.get('org')}:{a.get('value')} vs {b.get('org')}:{b.get('value')}  "
                  f"dc={sorted(norm_axes(cache.get(side_key(a,r['param'])))[0])}")
    print(f"  ... {len(seen)} distinct")
    print("\nwrote", OUT)

if __name__=="__main__":
    main()
