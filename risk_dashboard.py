"""Build a small, offline HTML report from verified experiment outputs."""
import html
import json
from pathlib import Path

import pandas as pd


def build_report(folder=Path("real_results")):
    folder = Path(folder)
    metrics = json.loads((folder / "metrics.json").read_text())
    policies = pd.read_csv(folder / "review_capacity.csv")
    scenario = pd.read_csv(folder / "hypothetical_cost_scenario.csv")
    required = {"policy", "review_share", "alerts", "fraud_found", "false_alarms",
                "precision", "recall", "precision_lift"}
    if not required.issubset(policies.columns):
        raise ValueError("Review capacity report is missing required columns")
    if "hypothetical_cost" not in scenario.columns:
        raise ValueError("Scenario report is missing costs")
    rows = []
    for _, r in policies.iterrows():
        rows.append(
            "<tr>" + "".join(
                "<td>" + html.escape(str(value)) + "</td>"
                for value in (
                    r.policy, f"{100*r.review_share:.1f}%", int(r.alerts),
                    int(r.fraud_found), int(r.false_alarms),
                    f"{100*r.precision:.2f}%", f"{100*r.recall:.2f}%",
                    f"{r.precision_lift:.1f}x"
                )
            ) + "</tr>"
        )
    title = "Fraud Review Capacity and Risk Analysis"
    output = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body{{font:16px system-ui,Arial,sans-serif;max-width:1100px;margin:35px auto;padding:0 18px;color:#172235}}
h1{{font-size:30px}} h2{{margin-top:32px}} p{{line-height:1.55}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:11px;border-bottom:1px solid #d8dfe8;text-align:left}}
th{{background:#edf2f8}} .scroll{{overflow-x:auto}}
small{{color:#526175}} .note{{border-left:4px solid #7b899c;padding:10px 16px;background:#f4f6f9}}
</style>
<h1>{title}</h1>
<p>Held-out test rows: {int(metrics["test_rows"]):,}. Labeled frauds: {int(metrics["test_fraud"]):,}.
Selected model: {html.escape(str(metrics["selected_model"]))}.</p>
<p>Test average precision: {float(metrics["test_average_precision"]):.4f}.
Test ROC-AUC: {float(metrics["test_roc_auc"]):.4f}.
Test fraud rate: {100*float(metrics["test_fraud_rate"]):.3f}%.</p>
<h2>Review workload by policy</h2>
<div class="scroll"><table><thead><tr><th>Policy</th><th>Review budget</th><th>Alerts</th>
<th>Frauds found</th><th>False alarms</th><th>Precision</th><th>Recall</th><th>Lift</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>How to interpret this</h2>
<p>Compare the model with amount-only and first-come review queues at the same alert budget.
A higher recall may require more reviewers and may also flag more legitimate transactions.</p>
<div class="note"><strong>Not measured savings.</strong> The separate cost scenario uses
illustrative assumptions, not actual company expenses or recovered losses. The public
ULB data covers only two days in 2013 and cannot establish production readiness.</div>
<p><small>Generated from local experiment outputs. No network access is needed to view this report.</small></p>
</html>"""
    target = folder / "risk_dashboard.html"
    target.write_text(output, encoding="utf-8")
    print(f"Saved {target}")
    return target


if __name__ == "__main__":
    build_report()
