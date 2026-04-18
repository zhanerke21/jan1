import json

def show(fname, label):
    with open(fname, encoding='utf-8') as f:
        d = json.load(f)
    mag = d['earthquake']['magnitude']
    print(f"\n{'='*90}")
    print(f"  {label} - Magnitude Mw {mag}")
    print(f"{'='*90}")
    total_f = 0
    total_l = 0
    total_b = 0
    neg_found = False
    for p in d['predictions']:
        total_f += p['est_fatalities']
        total_l += p['est_economic_loss']
        total_b += p['est_buildings_damaged']
        if p['est_fatalities'] < 0 or p['est_economic_loss'] < 0 or p['est_buildings_damaged'] < 0:
            neg_found = True
        parts = p['explanation'].split(' | ')
        mmi = parts[0].split(': ')[1] if len(parts) > 0 else '?'
        dist = parts[1].split(': ')[1] if len(parts) > 1 else '?'
        print(f"  {p['district_name']:12s}  MMI={mmi:>5s}  dist={dist:>7s}  "
              f"fatal={p['est_fatalities']:>8.0f}  "
              f"loss=${p['est_economic_loss']:>14,.0f}  "
              f"bld={p['est_buildings_damaged']:>6.0f}")
    print(f"  {'-'*86}")
    print(f"  {'TOTAL':12s}                          fatal={total_f:>8.0f}  "
          f"loss=${total_l:>14,.0f}  "
          f"bld={total_b:>6.0f}")
    if neg_found:
        print(f"  WARNING: NEGATIVE VALUES FOUND!")
    return total_f, total_l, total_b

r4 = show('tmp_mw4.json', 'Mw4.0')
r55 = show('tmp_mw55.json', 'Mw5.5')
r75 = show('tmp_mw75.json', 'Mw7.5')

print(f"\n{'='*90}")
print("  CHECK 1: Values increase with magnitude")
print(f"{'='*90}")
print(f"  Mw4.0  -> fatal={r4[0]:>8.0f}  loss=${r4[1]:>14,.0f}  bld={r4[2]:>6.0f}")
print(f"  Mw5.5  -> fatal={r55[0]:>8.0f}  loss=${r55[1]:>14,.0f}  bld={r55[2]:>6.0f}")
print(f"  Mw7.5  -> fatal={r75[0]:>8.0f}  loss=${r75[1]:>14,.0f}  bld={r75[2]:>6.0f}")
f_ok = r4[0] <= r55[0] <= r75[0]
l_ok = r4[1] <= r55[1] <= r75[1]
b_ok = r4[2] <= r55[2] <= r75[2]
print(f"  Fatalities increase: {'YES' if f_ok else 'NO'}")
print(f"  Loss increases:      {'YES' if l_ok else 'NO'}")
print(f"  Buildings increases: {'YES' if b_ok else 'NO'}")

print(f"\n{'='*90}")
print("  CHECK 2: Different values for different districts")
print(f"{'='*90}")
with open('tmp_mw55.json', encoding='utf-8') as f:
    d = json.load(f)
vals_f = [p['est_fatalities'] for p in d['predictions']]
vals_l = [p['est_economic_loss'] for p in d['predictions']]
vals_b = [p['est_buildings_damaged'] for p in d['predictions']]
print(f"  Unique fatality values: {len(set(vals_f))} of {len(vals_f)}")
print(f"  Unique loss values:     {len(set(vals_l))} of {len(vals_l)}")
print(f"  Unique building values: {len(set(vals_b))} of {len(vals_b)}")
print(f"  All fatalities same: {'YES (bug)' if len(set(vals_f))==1 else 'NO (ok)'}")
print(f"  All loss same:       {'YES (bug)' if len(set(vals_l))==1 else 'NO (ok)'}")
print(f"  All buildings same:  {'YES (bug)' if len(set(vals_b))==1 else 'NO (ok)'}")

print(f"\n{'='*90}")
print("  CHECK 3: Monotonicity by MMI (higher MMI = higher damage)")
print(f"{'='*90}")
by_mmi = sorted(d['predictions'],
                key=lambda x: float(x['explanation'].split(' | ')[0].split(': ')[1]),
                reverse=True)
print(f"  {'District':12s} {'MMI':>5s} {'fatal':>8s} {'loss':>14s} {'bld':>6s}")
for p in by_mmi:
    mmi = float(p['explanation'].split(' | ')[0].split(': ')[1])
    print(f"  {p['district_name']:12s} {mmi:>5.1f} {p['est_fatalities']:>8.0f} ${p['est_economic_loss']:>13,.0f} {p['est_buildings_damaged']:>6.0f}")

mono_f, mono_l, mono_b = True, True, True
for i in range(len(by_mmi)-1):
    mmi1 = float(by_mmi[i]['explanation'].split(' | ')[0].split(': ')[1])
    mmi2 = float(by_mmi[i+1]['explanation'].split(' | ')[0].split(': ')[1])
    if mmi1 > mmi2:
        if by_mmi[i]['est_fatalities'] < by_mmi[i+1]['est_fatalities']:
            mono_f = False
        if by_mmi[i]['est_economic_loss'] < by_mmi[i+1]['est_economic_loss']:
            mono_l = False
        if by_mmi[i]['est_buildings_damaged'] < by_mmi[i+1]['est_buildings_damaged']:
            mono_b = False
print(f"  Monotonic fatal by MMI: {'YES' if mono_f else 'NO'}")
print(f"  Monotonic loss by MMI:  {'YES' if mono_l else 'NO'}")
print(f"  Monotonic bld by MMI:   {'YES' if mono_b else 'NO'}")

# CHECK 4: Almaty vs Chengdu
print(f"\n{'='*90}")
print("  CHECK 4: Almaty vs Chengdu (Mw6.5)")
print(f"{'='*90}")
import subprocess, json
for city in ['almaty', 'chengdu']:
    import urllib.request
    data = json.dumps({"latitude":43.25 if city=='almaty' else 30.57,
                       "longitude":76.92 if city=='almaty' else 104.07,
                       "magnitude":6.5,"depth_km":10}).encode()
    req = urllib.request.Request('http://localhost:8000/predict',
                                  data=data, headers={'Content-Type':'application/json'})
    resp = urllib.request.urlopen(req)
    d = json.loads(resp.read())
    tf = sum(p['est_fatalities'] for p in d['predictions'])
    tl = sum(p['est_economic_loss'] for p in d['predictions'])
    tb = sum(p['est_buildings_damaged'] for p in d['predictions'])
    print(f"  {city.upper():10s}  fatal={tf:>8.0f}  loss=${tl:>14,.0f}  bld={tb:>6.0f}")
