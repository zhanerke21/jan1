import csv
import os

csv_path = os.path.join(os.path.dirname(__file__), "data", "historical_earthquakes.csv")

rows = []
with open(csv_path, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    for row in reader:
        src = row.get('source', '')
        if src in ('expert_est', 'regional'):
            row['target_type'] = 'expert_estimated'
        elif src == 'zero_case':
            row['target_type'] = 'zero_observed'
        else:
            row['target_type'] = 'allocated'
        rows.append(row)

with open(csv_path, 'w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

types = {}
for r in rows:
    tt = r['target_type']
    types[tt] = types.get(tt, 0) + 1
print(f"Fixed {len(rows)} rows. Types: {types}")
