import csv
from pathlib import Path

path = Path("maps/building_map.csv")
backup = Path("maps/building_map_symmetric_backup.csv")

if backup.exists():
    raise SystemExit(f"{backup} already exists; refusing to overwrite it.")

backup.write_bytes(path.read_bytes())

with path.open(newline="", encoding="utf-8") as file:
    rows = list(csv.reader(file))

assert len(rows) == 60
assert all(len(row) == 80 for row in rows)

for column in range(74, 78):
    assert rows[14][column] == "0"
    rows[14][column] = "100"

with path.open("w", newline="", encoding="utf-8") as file:
    csv.writer(file).writerows(rows)

print("Landmark added to row 15, columns 75–78.")
print("Backup created at maps/building_map_symmetric_backup.csv")
