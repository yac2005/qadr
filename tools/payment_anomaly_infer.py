#!/usr/bin/env python3
"""qadr-payment-anomaly inference. stdin JSON {"rows":[...], "vendors":[...], "history":[...]} or args --input csv --vendors --history -> JSON lines."""
import argparse, json, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'models' / 'qadr-payment-anomaly-v1'
FEATURES_DEFAULT = [
    "amount_vs_vendor_mean_ratio","amount_vs_vendor_max_ratio","is_new_vendor","is_new_account_for_vendor",
    "account_changed","same_account_other_vendors_count","invoice_seen_before","same_amount_date_vendor_count",
    "amount_zscore_vendor","missing_po_or_invoice","is_round_amount"
]

def load_artifact(model_dir=MODEL_DIR):
    return joblib.load(Path(model_dir)/"model.joblib")

def build_feature_row(row, vendors, hist):
    v = vendors[vendors["vendor_id"] == row.get("vendor_id")]
    hist_v = hist[hist["vendor_id"] == row.get("vendor_id")]
    known_vendor = len(v) > 0
    trusted_rib = str(v.iloc[0]["trusted_rib"]) if known_vendor else None
    mean_amt = float(v.iloc[0]["typical_amount_mean"]) if known_vendor else float(hist["amount"].mean()) if len(hist) else float(row.get("amount",0) or 0)
    max_amt = float(hist_v["amount"].max()) if len(hist_v) else mean_amt
    if len(hist_v) > 1:
        std_amt = float(hist_v["amount"].std())
    elif known_vendor and "typical_amount_std" in v.columns:
        std_amt = float(v.iloc[0]["typical_amount_std"])
    else:
        std_amt = max(mean_amt*0.2, 1.0)
    if std_amt == 0 or np.isnan(std_amt): std_amt = max(mean_amt*0.2, 1.0)
    amount = float(row.get("amount", 0) or 0)
    account = str(row.get("rib") or row.get("account_id") or "")
    invoice = str(row.get("invoice_id") or "")
    po = str(row.get("po_id") or "")
    same_account_other_vendors = int((vendors[vendors["trusted_rib"].astype(str) == account]["vendor_id"] != row.get("vendor_id")).sum()) if account and len(vendors) else 0
    hist_same = hist[hist["rib"].astype(str) == account] if account and len(hist) else hist.iloc[0:0]
    same_account_other_vendors = max(same_account_other_vendors, int((hist_same["vendor_id"] != row.get("vendor_id")).sum()))
    invoice_seen = int(((hist["invoice_id"].astype(str) == invoice) & (hist["vendor_id"] == row.get("vendor_id"))).sum() > 0) if invoice and len(hist) else 0
    same_day_amt_vendor = int(((hist["payment_date"].astype(str) == str(row.get("payment_date"))) & (hist["vendor_id"] == row.get("vendor_id")) & (hist["amount"].astype(float) == amount)).sum()) if len(hist) else 0
    missing_ref = int((not str(invoice).strip()) or (not str(po).strip()))
    is_round = int(amount % 10000 == 0) if amount else 0
    account_changed = int(bool(known_vendor and account and account != trusted_rib))
    is_new_account = int(bool(known_vendor and account and account != trusted_rib and ((hist_v["rib"].astype(str) == account).sum() == 0)))
    is_new_vendor = int(not known_vendor)
    return {
        "amount_vs_vendor_mean_ratio": amount / max(mean_amt, 1.0),
        "amount_vs_vendor_max_ratio": amount / max(max_amt, 1.0),
        "is_new_vendor": is_new_vendor,
        "is_new_account_for_vendor": is_new_account,
        "account_changed": account_changed,
        "same_account_other_vendors_count": same_account_other_vendors,
        "invoice_seen_before": invoice_seen,
        "same_amount_date_vendor_count": same_day_amt_vendor,
        "amount_zscore_vendor": (amount - mean_amt) / std_amt,
        "missing_po_or_invoice": missing_ref,
        "is_round_amount": is_round,
    }

def explain(feat):
    reasons=[]
    if feat["account_changed"] == 1: reasons.append({"feature":"account_changed","contribution":"high","value":1})
    if feat["is_new_account_for_vendor"] == 1: reasons.append({"feature":"is_new_account_for_vendor","contribution":"high","value":1})
    if feat["amount_vs_vendor_mean_ratio"] >= 3: reasons.append({"feature":"amount_vs_vendor_mean_ratio","contribution":"high","value":round(feat["amount_vs_vendor_mean_ratio"],3)})
    elif feat["amount_vs_vendor_mean_ratio"] >= 2: reasons.append({"feature":"amount_vs_vendor_mean_ratio","contribution":"medium","value":round(feat["amount_vs_vendor_mean_ratio"],3)})
    if feat["invoice_seen_before"] == 1: reasons.append({"feature":"invoice_seen_before","contribution":"high","value":1})
    if feat["same_account_other_vendors_count"] > 0: reasons.append({"feature":"same_account_other_vendors_count","contribution":"medium","value":int(feat["same_account_other_vendors_count"])})
    if feat["is_new_vendor"] == 1: reasons.append({"feature":"is_new_vendor","contribution":"medium","value":1})
    if feat["missing_po_or_invoice"] == 1: reasons.append({"feature":"missing_po_or_invoice","contribution":"low","value":1})
    if feat["same_amount_date_vendor_count"] > 0: reasons.append({"feature":"same_amount_date_vendor_count","contribution":"medium","value":int(feat["same_amount_date_vendor_count"])})
    return reasons[:5]

def band(score, th):
    hold = float(th.get('hold', 0.8)); review = float(th.get('review', 0.55))
    if score >= hold: return "hold_candidate"
    if score >= review: return "review_required"
    return "normal"

def score_rows(rows, vendors, hist, art):
    pipe, features = art["pipeline"], art.get("features", FEATURES_DEFAULT)
    th = art.get('thresholds', {})
    out = []
    for row in rows:
        feat = build_feature_row(row, vendors, hist)
        X = pd.DataFrame([feat])[features]
        raw = float(-pipe.decision_function(X)[0])
        score = float(1/(1+np.exp(-(raw - th.get("train_review_raw", raw)))))
        reasons = explain(feat)
        if feat["account_changed"] == 1 or feat["invoice_seen_before"] == 1:
            score = max(score, 0.90)
        b = band(score, th)
        out.append({
            "payment_id": row.get("payment_id") or row.get("id"),
            "anomaly_score": round(score,4),
            "is_anomaly": b != "normal",
            "risk_band": b,
            "top_reasons": reasons,
            "model": art.get("model","qadr-payment-anomaly-v1"),
            "version": art.get("version","0.1.0-basic")
        })
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_DIR))
    ap.add_argument("--vendors")
    ap.add_argument("--history")
    ap.add_argument("--input", help="CSV/JSONL of payment rows; else read stdin JSON")
    args = ap.parse_args()
    art = load_artifact(args.model)
    if args.input:
        vendors = pd.read_csv(args.vendors) if args.vendors else pd.DataFrame()
        hist = pd.read_csv(args.history) if args.history else pd.DataFrame()
        inp = Path(args.input)
        rows = pd.read_csv(inp).to_dict(orient="records") if inp.suffix.lower()==".csv" else [json.loads(l) for l in inp.open() if l.strip()]
        for r in score_rows(rows, vendors, hist, art): print(json.dumps(r, ensure_ascii=False))
        return
    raw = sys.stdin.buffer.read(2000000)
    req = json.loads(raw.decode('utf-8') or '{}')
    vendors = pd.DataFrame(req.get('vendors') or [])
    hist = pd.DataFrame(req.get('history') or [])
    rows = req.get('rows') or ([req['row']] if 'row' in req else [])
    print(json.dumps({'results': score_rows(rows, vendors, hist, art), 'model': art.get('model','qadr-payment-anomaly-v1'), 'version': art.get('version','0.1.0-basic')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
