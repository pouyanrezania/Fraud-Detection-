"""Draw the GitHub preview from the saved test results."""
import csv
from pathlib import Path

folder = Path(__file__).resolve().parent
with (folder / "review_capacity.csv").open() as file:
    rows = [r for r in csv.DictReader(file) if r["policy"] == "model"]
current = rows[1]
assert int(current["alerts"]) == 285
assert int(current["fraud_found"]) + int(current["false_alarms"]) == 285

mint = "#66e3ca"
white = "#f4f9ff"
gray = "#b4c9dd"
s = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="536" viewBox="0 0 1040 536" role="img"><title>Credit card fraud review at four queue sizes</title>']

def box(x, y, w, h, color, r=10):
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

def label(x, y, value, size=19, color=white, weight=400, anchor="start"):
    s.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{value}</text>')

box(0, 0, 1040, 536, "#0c2036", 18)
label(34, 44, "Credit Card Fraud Detection", 32, white, 700)
label(1002, 42, "POUYAN REZANIA", 16, mint, 700, "end")
label(35, 78, "56,962 test transactions    /    75 labeled fraud cases    /    0.5% review capacity", 19, gray)

cards = [
    ("Sent for review", current["alerts"], white),
    ("Fraud cases found", current["fraud_found"] + " of 75", mint),
    ("False alarms", current["false_alarms"], "#ffc489"),
    ("Recall", f"{float(current['recall']):.1%}", mint)
]
for i, (name, value, color) in enumerate(cards):
    x = 34 + i*246
    box(x, 103, 234, 105, "#193551")
    label(x+18, 135, name, 18, gray)
    label(x+18, 185, value, 38, color, 700)

label(34, 252, "Transactions reviewed", 19, white, 700)
label(285, 252, "Fraud cases found out of 75", 19, white, 700)
label(1000, 252, "False alarms", 19, white, 700, "end")
for i, row in enumerate(rows):
    y = 294 + i*41
    n = int(row["fraud_found"])
    color = mint if i == 1 else "#89aedd"
    label(36, y, f"{int(row['alerts']):,}", 21, color, 700)
    label(145, y, f"{float(row['review_share']):.1%}", 18, gray)
    box(285, y-16, 453, 16, "#254361", 5)
    box(285, y-16, round(453*n/75), 16, color, 5)
    label(761, y, n, 21, color, 700)
    label(999, y, f"{int(row['false_alarms']):,}", 21, white, 400, "end")

box(34, 440, 972, 2, "#284660", 0)
label(35, 479, "Doubling the queue from 285 to 570 added one fraud case and 284 false alarms.", 21, mint, 700)
label(35, 512, "ULB / Worldline   ·   September 2013   ·   Historical test   ·   Class-weighted logistic regression", 16, gray)
s.append("</svg>")
(folder/"review.svg").write_text("\n".join(s)+"\n")
