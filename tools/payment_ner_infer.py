#!/usr/bin/env python3
"""qadr-payment-ner-fr inference. stdin JSON {"text":"..."} or {"rows":[{"id","text"}]} -> JSON."""
import argparse, json, sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / 'models' / 'qadr-payment-ner-fr'

def load_model(model_dir=MODEL_DIR):
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(str(model_dir), local_files_only=True)
    model.eval()
    id2label = {int(k):v for k,v in model.config.id2label.items()}
    return tok, model, id2label

def normalize(ent_type, text):
    t = " ".join(text.split())
    if ent_type == "AMOUNT":
        raw = t.replace(" ", "").replace("\u00a0","")
        if "," in raw and "." in raw:
            raw = raw.replace(".","").replace(",",".")
        elif "," in raw:
            raw = raw.replace(",",".")
        # strip currency tokens for value
        import re
        cur = None
        m = re.search(r'\b(DZD|DA|EUR|USD)\b', t, re.I)
        if m: cur = m.group(1).upper().replace('DA','DZD')
        val = re.sub(r'[^0-9.]','', raw)
        return {"value": val, "currency": cur or "DZD"}
    if ent_type == "RIB":
        return t.replace(" ", "").replace("-","")
    if ent_type in ("INVOICE_ID","PO_ID","PAYMENT_REF"):
        return t.upper()
    return t

def predict(text, tok, model, id2label, max_len=256):
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=max_len, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    with torch.no_grad():
        logits = model(**enc).logits[0]
    probs = torch.softmax(logits, dim=-1)
    pred_ids = probs.argmax(dim=-1).tolist()
    confs = probs.max(dim=-1).values.tolist()
    spans=[]; cur=None
    for (start,end), pid, conf in zip(offsets, pred_ids, confs):
        if start==end:
            if cur: spans.append(cur); cur=None
            continue
        label = id2label[int(pid)]
        if label.startswith("B-"):
            if cur: spans.append(cur)
            cur={"type":label[2:],"start":int(start),"end":int(end),"confidence":float(conf),"parts":[(start,end,conf)]}
        elif label.startswith("I-") and cur and cur["type"]==label[2:]:
            cur["end"]=int(end); cur["parts"].append((start,end,conf))
        else:
            if cur: spans.append(cur); cur=None
    if cur: spans.append(cur)
    entities=[]
    for s in spans:
        txt = text[s["start"]:s["end"]]
        entities.append({
            "type": s["type"], "text": txt, "start": s["start"], "end": s["end"],
            "confidence": round(sum(c for _,_,c in s["parts"])/len(s["parts"]), 4),
            "normalized": normalize(s["type"], txt)
        })
    return entities

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_DIR))
    ap.add_argument("--text")
    ap.add_argument("--input")
    args = ap.parse_args()
    tok, model, id2label = load_model(args.model)
    if args.text:
        items=[{"id":"input_1","text":args.text}]
    elif args.input:
        items=[]
        for line in Path(args.input).open():
            line=line.strip()
            if not line: continue
            items.append(json.loads(line) if line.startswith('{') else {"id":f"line_{len(items)+1}","text":line})
    else:
        raw = sys.stdin.buffer.read(2000000).decode('utf-8').strip()
        if not raw: items=[]
        else:
            obj = json.loads(raw)
            if isinstance(obj, dict) and 'text' in obj and 'rows' not in obj:
                items=[{"id":obj.get('id','input_1'),"text":obj['text']}]
            elif isinstance(obj, dict) and 'rows' in obj:
                items=obj['rows']
            elif isinstance(obj, list):
                items=obj
            else:
                items=[obj]
    out=[]
    for item in items:
        ents = predict(item["text"], tok, model, id2label)
        out.append({"id": item.get("id"), "entities": ents, "pii_entities": [], "model": "qadr-payment-ner-fr", "version": "0.1.0-basic"})
    if len(out)==1 and args.text:
        print(json.dumps(out[0], ensure_ascii=False))
    else:
        print(json.dumps({'results':out, 'model':'qadr-payment-ner-fr','version':'0.1.0-basic'}, ensure_ascii=False))

if __name__ == '__main__':
    main()
