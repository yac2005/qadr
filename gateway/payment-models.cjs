'use strict';
const path = require('node:path');
const {spawn} = require('node:child_process');
const fs = require('node:fs');
const ROOT = path.resolve(__dirname, '..');

function pickPython() {
  const candidates = [
    process.env.QADR_PAYMENT_PYTHON,
    process.env.SATR_NER_PYTHON,
    path.join(ROOT, '.venv', 'bin', 'python'),
    '/home/kali/Desktop/everything/content/post1/video/projects/QADAR-main/.venv/bin/python',
    'python3',
    'python'
  ].filter(Boolean);
  for (const p of candidates) {
    if (p === 'python3' || p === 'python') return p;
    if (fs.existsSync(p)) return p;
  }
  return 'python3';
}
const PY = pickPython();

function runPy(script, payload, timeoutMs=30000) {
  return new Promise((resolve, reject) => {
    const child = spawn(PY, [script], {cwd: ROOT, stdio: ['pipe','pipe','pipe'], env: {...process.env, PYTHONUTF8:'1'}});
    let out='', err=''; let done=false;
    const finish = (e, v) => { if(done) return; done=true; clearTimeout(t); e?reject(e):resolve(v); };
    const t = setTimeout(()=>{ try{child.kill();}catch{} finish(Object.assign(Error('PAYMENT_MODEL_TIMEOUT'),{code:'PAYMENT_MODEL_TIMEOUT'})); }, timeoutMs);
    child.stdout.on('data', d => { out += d; if(out.length>2000000){ try{child.kill();}catch{} finish(Object.assign(Error('PAYMENT_MODEL_OUTPUT_LIMIT'),{code:'PAYMENT_MODEL_OUTPUT_LIMIT'})); } });
    child.stderr.on('data', d => { err += d; if(err.length>20000) err = err.slice(-20000); });
    child.on('error', () => finish(Object.assign(Error('PAYMENT_MODEL_RUNTIME_UNAVAILABLE'),{code:'PAYMENT_MODEL_RUNTIME_UNAVAILABLE'})));
    child.on('close', code => {
      if(code !== 0) return finish(Object.assign(Error('PAYMENT_MODEL_FAILED'),{code:'PAYMENT_MODEL_FAILED',detail:err.slice(-500)}));
      try { resolve(JSON.parse(out)); } catch { finish(Object.assign(Error('PAYMENT_MODEL_BAD_JSON'),{code:'PAYMENT_MODEL_BAD_JSON'})); }
    });
    child.stdin.on('error', ()=>{});
    child.stdin.end(JSON.stringify(payload));
  });
}

async function extractPaymentEntities({text, sourceDocumentId='doc-1'}={}) {
  if (typeof text !== 'string' || !text.trim() || text.length > 12000) throw Object.assign(Error('TEXT_REQUIRED'),{code:'TEXT_REQUIRED'});
  const res = await runPy(path.join(ROOT,'tools','payment_ner_infer.py'), {id: sourceDocumentId, text});
  // res is either single object or {results:[...]}
  const item = (res && res.results && res.results[0]) ? res.results[0] : res;
  return {
    sourceDocumentId,
    modelVersion: (item && item.model) ? `${item.model}/${item.version||'v1'}` : 'qadr-payment-ner-fr/0.1.0-basic',
    offsetUnit: 'utf16',
    mode: 'local-transformers',
    entities: (item && item.entities) || []
  };
}

function buildVendorHistoryFromBatch(batch) {
  // Build minimal vendor/history context from the in-session batch references/settlements so the anomaly model can score.
  const refs = (batch && batch.references) || [];
  const vendors = refs.map(r => ({
    vendor_id: r.supplier,
    trusted_rib: (r.accounts && r.accounts[0]) || '',
    typical_amount_mean: (r.invoices && r.invoices.length) ? (r.invoices.reduce((n,i)=>n+(i.due||0),0)/r.invoices.length/100) : 0,
    typical_amount_std: 0
  }));
  const history = [];
  for (const s of ((batch && batch.settlements) || [])) {
    history.push({vendor_id:s.supplier, amount:(s.amount||0)/100, rib:'', account_id:'', invoice_id:s.invoice, po_id:'', payment_date:'', currency:s.currency||'DZD'});
  }
  // also treat reference invoices as historical baseline
  for (const r of refs) {
    for (const inv of (r.invoices||[])) {
      history.push({vendor_id:r.supplier, amount:(inv.due||0)/100, rib:(r.accounts&&r.accounts[0])||'', account_id:(r.accounts&&r.accounts[0])||'', invoice_id:inv.id, po_id:'', payment_date:'', currency:inv.currency||'DZD'});
    }
  }
  return {vendors, history};
}

async function scorePaymentAnomaly({rowId, batchVersion}={}, batch) {
  if (typeof rowId !== 'string' || !rowId.trim() || !Number.isInteger(batchVersion)) throw Object.assign(Error('INVALID_ANOMALY_CONTRACT'),{code:'INVALID_ANOMALY_CONTRACT'});
  if (!batch || batch.version !== batchVersion) throw Object.assign(Error('STALE_MODEL_RESULT'),{code:'STALE_MODEL_RESULT'});
  const row = (batch.rows||[]).find(r => r.id === rowId);
  if (!row) throw Object.assign(Error('ROW_NOT_FOUND'),{code:'ROW_NOT_FOUND'});
  const {vendors, history} = buildVendorHistoryFromBatch(batch);
  const payload = {
    vendors,
    history,
    rows: [{
      payment_id: row.id,
      vendor_id: row.supplier,
      amount: (row.amount||0)/100,
      currency: row.currency || 'DZD',
      rib: row.account || '',
      account_id: row.account || '',
      invoice_id: row.invoice || '',
      po_id: row.po || '',
      payment_date: row.due || (row.created ? String(row.created).slice(0,10) : '')
    }]
  };
  const res = await runPy(path.join(ROOT,'tools','payment_anomaly_infer.py'), payload);
  const r = (res && res.results && res.results[0]) || res || {};
  const score = typeof r.anomaly_score === 'number' ? r.anomaly_score : 0;
  const riskBand = r.risk_band === 'hold_candidate' ? 'high' : r.risk_band === 'review_required' ? 'medium' : 'low';
  return {
    rowId,
    batchVersion,
    modelVersion: (r.model ? `${r.model}/${r.version||'v1'}` : 'qadr-payment-anomaly-v1'),
    score,
    riskBand,
    reasonSource: 'qadr-payment-anomaly-v1',
    factors: (r.top_reasons||[]).map(x => x.feature),
    topReasons: r.top_reasons || [],
    isAnomaly: !!r.is_anomaly
  };
}

module.exports = {extractPaymentEntities, scorePaymentAnomaly};
