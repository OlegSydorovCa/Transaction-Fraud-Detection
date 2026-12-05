"""Local demo of the risk_appetite parameter. No AWS needed.

Scores five real transactions from fraudTest.csv at several risk_appetite values and prints the decisions.
Run from anywhere with a Python environment that has the layer dependencies (scikit-learn 1.7.1, pandas, ...):

    python serverless/demo/demo_local.py
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
os.environ.setdefault("MODEL_PATH", str(ROOT / "models" / "fraud_model.joblib"))
os.environ.setdefault("POLICY_PATH", str(ROOT / "models" / "risk_policy.json"))
sys.path.insert(0, str(HERE.parent))

import lambda_function as lf  # noqa: E402  (loads the model once)

DIALS = (0.0, 0.2, 0.3, 0.5, 0.6, 0.7, 1.0)
transactions = json.loads((HERE / "demo_transactions.json").read_text(encoding="utf-8"))

votes_needed = [lf.dial_votes(d, lf.FPR_BY_VOTES, **lf.DIAL_ANCHORS) for d in DIALS]
name_width = max(len(t["name"]) for t in transactions) + 2
print("F = flag, A = approve. The threshold row is the number of the 100 trees that must vote fraud.\n")
print(f"{'risk_appetite':<{name_width + 18}}" + "".join(f"{d:>6}" for d in DIALS))
print(f"{'threshold (tree votes)':<{name_width + 18}}" + "".join(f"{v:>6}" for v in votes_needed))
print("-" * (name_width + 18 + 6 * len(DIALS)))
for item in transactions:
    results = [lf.lambda_handler({"transaction": item["transaction"], "risk_appetite": d}, None) for d in DIALS]
    marks = "".join(f"{('F' if r['flag'] else 'A'):>6}" for r in results)
    label = f"{item['name']} [{item['actually']}]"
    print(f"{label:<{name_width + 18}}{marks}   score {results[0]['score']:.2f}")
