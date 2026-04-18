import json

with open("tmp_full.json", encoding="utf-8") as f:
    d = json.load(f)

# Pretty print first 2 predictions
print(json.dumps({
    "earthquake": d["earthquake"],
    "predictions": d["predictions"][:2],
    "summary": d["summary"],
    "alerts_count": len(d["alerts"]),
    "total_districts": len(d["predictions"])
}, indent=2, ensure_ascii=False))

# Schema check
print("\n" + "="*70)
print("SCHEMA CHECK")
print("="*70)

required_top = ["earthquake", "predictions", "summary", "alerts"]
for key in required_top:
    present = key in d
    print(f"  Top-level '{key}': {'PRESENT' if present else 'MISSING'}")

req_pred = ["district_id", "district_name", "city_name",
            "est_fatalities", "est_economic_loss", "est_buildings_damaged",
            "confidence_score", "recommended_resources", "explanation", "timestamp"]

p = d["predictions"][0]
print(f"\n  Prediction fields ({len(p)} fields):")
for key in req_pred:
    present = key in p
    val = p.get(key, "N/A")
    if isinstance(val, dict):
        val = json.dumps(val)
    print(f"    '{key}': {'PRESENT' if present else 'MISSING'} -> {val}")

# Check required_resources sub-fields
req_res = ["rescue_teams", "medical_kits", "temporary_shelters"]
res = p["recommended_resources"]
print(f"\n  recommended_resources fields:")
for key in req_res:
    present = key in res
    print(f"    '{key}': {'PRESENT' if present else 'MISSING'} -> {res.get(key, 'N/A')}")

# Check missing fields from claimed schema
print(f"\n  Missing from claimed schema:")
claimed = ["est_fatalities_95ci", "data_sources_used"]
for key in claimed:
    present = key in p
    print(f"    '{key}': {'PRESENT' if present else 'MISSING'}")

# Extra fields not in schema
extra = set(p.keys()) - set(req_pred)
if extra:
    print(f"\n  EXTRA fields (not in schema): {extra}")
