'use strict';
const http=require('node:http'),fs=require('node:fs'),path=require('node:path'),{spawn}=require('node:child_process'),{randomBytes}=require('node:crypto');
const {ChatSession}=require('./chat-core.cjs');
const {Usage}=require('./usage.cjs');
const {Payments}=require('./payments.cjs');
const {extractPaymentEntities,scorePaymentAnomaly}=require('./payment-models.cjs');
const root=path.resolve(__dirname,'..');
function loadEnv(){const p=path.join(root,'.env');if(fs.existsSync(p))process.loadEnvFile(p);}
function sdk(data,signal,{syntheticWireCheck=false}={}){return new Promise((resolve,reject)=>{
 const child=spawn(process.env.QADR_PYTHON||'python',[path.join(__dirname,'gemini.py'),...(syntheticWireCheck?['--synthetic-wire-check']:[])],{windowsHide:true,stdio:['pipe','pipe','pipe'],env:{...process.env,PYTHONUTF8:'1'}});
 let output='',done=false;
 const finish=(error,value)=>{if(done)return;done=true;clearTimeout(timer);signal?.removeEventListener('abort',abort);error?reject(Error(error)):resolve(value);};
 const abort=()=>{child.kill();finish('PROVIDER_CANCELLED');};
 const timer=setTimeout(()=>{child.kill();finish('PROVIDER_TIMEOUT');},45000);
 signal?.addEventListener('abort',abort,{once:true});if(signal?.aborted)abort();
 child.stdout.on('data',b=>{output+=b;if(output.length>1000000){child.kill();finish('PROVIDER_RESPONSE_LIMIT');}});
 child.stderr.on('data',()=>{}); // SDK diagnostics may contain request data; never forward them.
 child.on('error',()=>finish('PROVIDER_RUNTIME_UNAVAILABLE'));
 child.on('close',()=>{try{const r=JSON.parse(output);r.error?finish(r.error):finish(null,r);}catch{finish('PROVIDER_UNAVAILABLE');}});
 child.stdin.on('error',()=>{});child.stdin.end(JSON.stringify(data));
});}
async function discover(){
 if(!process.env.GEMINI_API_KEY)return {model:null,error:'GEMINI_KEY_MISSING'};
 try{
  const {models}=await sdk({operation:'models'});
  const requested=process.env.GEMINI_MODEL;
  // Verified hackathon default; never retry silently with a different model.
  const model=requested?(models.includes(requested)?requested:null):(models.includes('gemini-3.8-flash')?'gemini-3.8-flash':null);
  return {model,error:model?null:'MODEL_UNAVAILABLE'};
 }catch(e){return {model:null,error:e.message};}
}
function createServer({model=null,error=null,provider=async(payload,signal)=>sdk({operation:'generate',...payload},signal),port=8790}={}){
 const sessions=new Map(),origin=`http://127.0.0.1:${port}`;
 const sweep=setInterval(()=>{for(const [id,s]of sessions)if(Date.now()-s.touched>900000){s.chat.reset();sessions.delete(id);}},30000);sweep.unref();
 const server=http.createServer(async(req,res)=>{
  res.setHeader('Cache-Control','no-store');res.setHeader('X-Content-Type-Options','nosniff');res.setHeader('Referrer-Policy','no-referrer');res.setHeader('X-Frame-Options','DENY');
  const json=(code,data)=>{res.writeHead(code,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(data));};
  if(req.headers.host!==`127.0.0.1:${port}`||req.headers.origin&&req.headers.origin!==origin||req.headers['sec-fetch-site']==='cross-site')return json(403,{error:'ORIGIN_DENIED'});
  const url=new URL(req.url,origin);
  let id=(req.headers.cookie||'').match(/(?:^|; )qadr=([a-f0-9]{64})(?:;|$)/)?.[1],session=sessions.get(id);
  if(req.method==='GET'&&['/','/index.html','/Satr.html','/welcome.html'].includes(url.pathname)){
   if(!session){if(sessions.size>=16)return json(429,{error:'SESSION_LIMIT'});id=randomBytes(32).toString('hex');session={chat:new ChatSession({model,provider:async(...args)=>{session.externalAttempted=true;return provider(...args);}}),touched:Date.now(),requests:[],usage:new Usage()};sessions.set(id,session);res.setHeader('Set-Cookie',`qadr=${id}; HttpOnly; SameSite=Strict; Path=/`);}
   const file=url.pathname==='/welcome.html'?'welcome.html':'Satr.html';
   let html=fs.readFileSync(path.join(root,'public',file),'utf8').replace("connect-src 'none'","connect-src 'self'");
   res.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});return res.end(html);
  }
  if(!session)return json(401,{error:'SESSION_REQUIRED'});
  session.touched=Date.now();session.requests=session.requests.filter(t=>t>Date.now()-60000);
  if(!session.payments)session.payments=new Payments();
  if(req.method==='GET'&&url.pathname==='/api/payments/state')return json(200,session.payments.read());
  if(req.method==='GET'&&url.pathname==='/api/payments/capabilities')return json(200,{mode:'synthetic-session',ner:{available:true,model:'qadr-payment-ner-fr/0.1.0-basic',coverage:'FR payment entities (VENDOR/BENEFICIARY/RIB/ACCOUNT/INVOICE/PO/REF/AMOUNT/CURRENCY/DATE)',runtime:'local-transformers'},anomaly:{available:true,model:'qadr-payment-anomaly-v1/0.1.0-basic',coverage:'tabular payment anomaly scoring',runtime:'local-sklearn-joblib'},authentication:false,bank:false,subscription:false,webhooks:false,antivirus:false,storage:'session memory / 15 minutes idle'});
  if(session.requests.length>=60)return json(429,{error:'RATE_LIMIT'});session.requests.push(Date.now());
  if(req.method==='GET'&&url.pathname==='/api/resources')return json(200,session.usage.snapshot(model));
  if(req.method==='GET'&&url.pathname==='/api/status')return json(200,{model,error,mode:'synthetic-only rules-based demo',provider:'Google Gemini',policy:require('./chat-core.cjs').POLICY,storage:'memory, 15 minute idle expiry',ocr:false});
  if(req.method==='GET'&&url.pathname==='/api/skills')return json(200,{version:'qadr-skills/1',skills:Object.values(require('../src/skills.js').registry)});
  if(req.method!=='POST'||req.headers.origin!==origin||req.headers['x-qadr-request']!=='1'||req.headers['content-type']!=='application/json')return json(403,{error:'REQUEST_DENIED'});
  let size=0,chunks=[];
  try{
   for await(const chunk of req){size+=chunk.length;if(size>80000){json(413,{error:'REQUEST_LIMIT'});req.destroy();return;}chunks.push(chunk);}
   const body=JSON.parse(Buffer.concat(chunks).toString('utf8'));
   if(!body||typeof body!=='object'||Array.isArray(body))throw Error('INVALID_REQUEST');
   const chat=session.chat;
   if(url.pathname==='/api/resources/pricing'){session.usage.configure(body);return json(200,session.usage.snapshot(model));}
   if(url.pathname==='/api/payments/command')return json(200,await session.usage.measure('LOCAL',()=>session.payments.command(body)));
   if(url.pathname==='/api/payments/review')return json(200,await session.usage.measure('LOCAL',()=>session.payments.review(body)));
   if(url.pathname==='/api/payments/verify')return json(200,session.payments.verify());
   if(url.pathname==='/api/payments/replay')return json(200,session.payments.replay(body.key));
   if(url.pathname==='/api/payments/ner'){try{return json(200,await extractPaymentEntities(body));}catch(e){const safe=/^[A-Z][A-Z0-9_]{1,80}$/.test(e.message)?e.message:'PAYMENT_MODEL_FAILED';return json(400,{error:safe});}}
   if(url.pathname==='/api/payments/anomaly'){try{const scored=await scorePaymentAnomaly(body,session.payments.state.batch);session.payments.state.batch.models[body.rowId]=scored;session.payments.event('anomaly_scored',{rowId:body.rowId,score:scored.score,riskBand:scored.riskBand,modelVersion:scored.modelVersion});session.payments.state.revision++;return json(200,scored);}catch(e){const code=/^[A-Z][A-Z0-9_]{1,80}$/.test(e.message)?e.message:'PAYMENT_MODEL_FAILED';const status=e.code==='STALE_MODEL_RESULT'||e.code==='ROW_NOT_FOUND'||e.code==='INVALID_ANOMALY_CONTRACT'?400:500;return json(status,{error:code});}}
   if(url.pathname==='/api/reset'){chat.reset();return json(200,{ok:true});}
   if(url.pathname==='/api/cancel'){chat.invalidate();return json(200,{ok:true});}
   if(url.pathname==='/api/prepare')return json(200,await session.usage.measure('LOCAL',()=>chat.prepare(body)));
   if(url.pathname==='/api/send'){session.externalAttempted=false;return json(200,await session.usage.measure(chat.pending?.route||'PROTECTED_AI',async()=>{const result=await chat.send(body);return {...result,usage:chat.lastUsage};},{external:()=>session.externalAttempted}));}
   if(url.pathname==='/api/restore'){if(body.approved!==true)throw Error('APPROVAL_REQUIRED');return json(200,{text:chat.restore()});}
   return json(404,{error:'NOT_FOUND'});
  }catch(e){const safe=/^[A-Z][A-Z0-9_]{1,80}$/.test(e.message)?e.message:'REQUEST_FAILED';return json(400,{error:safe});}
 });
 server.requestTimeout=15000;server.headersTimeout=10000;server.maxConnections=32;
 server.on('close',()=>{clearInterval(sweep);for(const s of sessions.values())s.chat.reset();});
 return server;
}
if(require.main===module){loadEnv();discover().then(status=>{const port=Number(process.env.QADR_PORT||8790);if(!Number.isInteger(port)||port<1024||port>65535)throw Error('INVALID_PORT');const server=createServer({...status,port});server.on('error',()=>{console.error('QADR_START_FAILED');process.exitCode=1;});server.listen(port,'127.0.0.1',()=>console.log(`QADR: http://127.0.0.1:${port} | ${status.model||status.error} | SYNTHETIC ONLY`));});}
module.exports={createServer,discover,sdk,loadEnv};
