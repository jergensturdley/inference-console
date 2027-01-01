/* ============================== helpers ============================== */
const $=(s,r=document)=>r.querySelector(s);
const $$=(s,r=document)=>Array.from(r.querySelectorAll(s));
if(!('switch' in HTMLInputElement.prototype)){
  document.documentElement.classList.add('no-native-switch');
  $$('input[type="checkbox"][switch]').forEach(el=>el.setAttribute('role','switch'));
}
const esc=v=>String(v==null?'':v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const n0=v=>Number(v||0).toLocaleString();
const gib=b=>(Number(b||0)/1073741824).toFixed(2)+' GB';
const ago=t=>{const s=Date.now()/1000-(t||0);if(s<60)return'just now';if(s<3600)return((s/60)|0)+'m ago';
  if(s<86400)return((s/3600)|0)+'h ago';return((s/86400)|0)+'d ago'};
const fmtUp=s=>{s=s|0;const h=(s/3600)|0,m=((s%3600)/60)|0;return h?h+'h '+m+'m':m?m+'m '+(s%60)+'s':s+'s'};

/* X-IC fetch wrapper */
// Every same-origin request carries X-IC: the server rejects state-changing /api calls
// without it (CSRF guard), so no call site can forget it.
(()=>{
  const _fetch=window.fetch.bind(window);
  window.fetch=function(u,o){
    const url=typeof u==='string'?u:(u&&u.url)||'';
    const same=url.charAt(0)==='/'&&url.charAt(1)!=='/'||url.indexOf(location.origin+'/')===0;
    if(!same)return _fetch(u,o);
    o=Object.assign({},o||{});
    const h=new Headers(o.headers||{});h.set('X-IC','1');o.headers=h;
    return _fetch(u,o);
  };
})();
/* end X-IC */
function authRedirect(){
  if(location.pathname==='/login')return;
  location.href='/login?next='+encodeURIComponent(location.pathname+location.search+location.hash);
}
// FastAPI error bodies: 422 gives a list of {loc,msg}; some handlers return objects.
function fmtDetail(j){
  if(j==null)return '';
  if(typeof j==='string')return j;
  const d=(typeof j==='object'&&'detail' in j)?j.detail:j;
  if(d==null)return '';
  if(typeof d==='string')return d;
  if(Array.isArray(d))return d.map(e=>{
    if(e&&typeof e==='object'&&'msg' in e){
      const loc=(Array.isArray(e.loc)?e.loc:[]).filter(x=>x!=='body'&&x!=='query'&&x!=='path');
      return (loc.length?loc.join('.')+': ':'')+e.msg;
    }
    return typeof e==='string'?e:JSON.stringify(e);
  }).join('; ');
  return JSON.stringify(d);
}
async function errText(r){
  let d=await r.text();
  try{d=fmtDetail(JSON.parse(d))||d}catch(e){}
  return String(d).slice(0,400);
}
async function api(url,opt){
  const r=await fetch(url,opt);
  if(r.status===401){authRedirect();throw new Error('session expired, signing in again')}
  if(!r.ok)throw new Error(await errText(r));
  return r.json();
}
const post=(u,b)=>api(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
// In-flight guard for interval pollers: a slow endpoint must not stack requests.
const INFLIGHT={};
function poll(name,fn){
  if(INFLIGHT[name])return Promise.resolve();
  INFLIGHT[name]=true;
  let p;try{p=Promise.resolve(fn())}catch(e){p=Promise.resolve()}
  return p.catch(()=>{}).finally(()=>{INFLIGHT[name]=false});
}

async function copy(text,label){
  try{await navigator.clipboard.writeText(text)}
  catch(e){
    const ta=document.createElement('textarea');ta.value=text;ta.style.position='fixed';ta.style.opacity='0';
    document.body.appendChild(ta);ta.select();
    let ok=false;try{ok=document.execCommand('copy')}catch(_){}
    ta.remove();if(!ok)return toast('Clipboard blocked by the browser — select and copy manually','err');
  }
  toast((label||'Copied')+' · '+String(text).slice(0,60),'ok',2400);
}

/* ============================== toasts & sound ============================== */
const MOBILE_MQ=matchMedia('(max-width: 600px)');
// opts: {sticky, actions:[{label,run}]}. Errors get role=alert and a Copy button, and on
// phones they stay until tapped so a message that scrolled past can still be read.
function toast(msg,kind,ms,opts){
  kind=kind||'info';opts=opts||{};
  const t=document.createElement('div');t.className='toast '+kind;
  if(kind==='err')t.setAttribute('role','alert');
  t.innerHTML='<span class="ti"></span><div class="tm"><div>'+esc(msg)+'</div></div>';
  const kill=()=>{t.classList.add('out');setTimeout(()=>t.remove(),180)};
  const acts=(opts.actions||[]).slice();
  if(kind==='err')acts.push({label:'Copy',keep:true,run:()=>copy(String(msg),'Error')});
  if(acts.length){
    const bar=document.createElement('div');bar.className='tacts';
    acts.forEach(a=>{
      const b=document.createElement('button');b.type='button';b.className='btn xs';b.textContent=a.label;
      b.addEventListener('click',ev=>{ev.stopPropagation();try{a.run()}catch(_){}if(!a.keep)kill()});
      bar.appendChild(b);
    });
    t.querySelector('.tm').appendChild(bar);
  }
  $('#toasts').appendChild(t);
  t.addEventListener('click',kill);
  const sticky=opts.sticky||ms===0||(kind==='err'&&MOBILE_MQ.matches);
  if(!sticky)setTimeout(kill,ms||(kind==='err'?9000:4000));
  return t;
}

function playReadyChime(){
  try{
    const Ctx=window.AudioContext||window.webkitAudioContext;
    if(!Ctx)return;
    const ctx=new Ctx();
    const notes=[523.25,659.25,783.99];
    notes.forEach((f,i)=>{
      const o=ctx.createOscillator(),g=ctx.createGain();
      o.type='sine';o.frequency.value=f;
      g.gain.setValueAtTime(0.0001,ctx.currentTime+i*0.09);
      g.gain.exponentialRampToValueAtTime(0.08,ctx.currentTime+i*0.09+0.02);
      g.gain.exponentialRampToValueAtTime(0.0001,ctx.currentTime+i*0.09+0.28);
      o.connect(g);g.connect(ctx.destination);
      o.start(ctx.currentTime+i*0.09);o.stop(ctx.currentTime+i*0.09+0.3);
    });
  }catch(e){}
}

/* ============================== native dialogs & light-dismiss ============================== */
$$('dialog').forEach(dlg=>{
  dlg.addEventListener('close',()=>{dlg.returnValue='';});
  if(!('closedBy' in HTMLDialogElement.prototype)&&dlg.getAttribute('closedby')==='any'){
    dlg.addEventListener('click',e=>{
      if(e.target!==dlg)return;
      const r=dlg.getBoundingClientRect();
      const inside=r.top<=e.clientY&&e.clientY<=r.top+r.height&&r.left<=e.clientX&&e.clientX<=r.left+r.width;
      if(!inside)dlg.close();
    });
  }
});
// Tie each form label to its control (for=) so tapping the label focuses it and screen
// readers announce it; labels that wrap their own control (switches) are left alone.
$$('.field').forEach(f=>{
  const l=f.querySelector(':scope > label');
  if(!l||l.htmlFor||l.querySelector('input,select,textarea'))return;
  const c=f.querySelector('input[id],select[id],textarea[id]');
  if(c)l.htmlFor=c.id;
});
document.addEventListener('click',e=>{
  const c=e.target.closest('[data-close]');
  if(c){const d=document.getElementById(c.dataset.close);if(d&&d.open)d.close();}
});

let cfRes=null;
const cfDlg=$('#confirmdlg');
// The event comes late: by then a follow-up question may already be open, and must not be cancelled.
cfDlg.addEventListener('close',()=>{if(cfRes&&!cfDlg.open){const r=cfRes;cfRes=null;r(false);}});
$('#cf-no').addEventListener('click',()=>{if(cfRes){const r=cfRes;cfRes=null;cfDlg.close();r(false);}});
$('#cf-yes').addEventListener('click',()=>{if(cfRes){const r=cfRes;cfRes=null;cfDlg.close();r(true);}});
function confirmDlg(title,msg,okLabel,danger){
  return new Promise(res=>{
    if(cfDlg.open)cfDlg.close();
    if(cfRes){const r=cfRes;cfRes=null;r(false);}
    $('#cf-title').textContent=title||'Confirm';
    $('#cf-msg').innerHTML=msg||'';
    const yes=$('#cf-yes');
    yes.textContent=okLabel||'Confirm';
    yes.className='btn '+(danger?'danger':'primary');
    cfRes=res;
    cfDlg.showModal();
    $('#cf-no').focus();
  });
}

/* ============================== theme ============================== */
const SUN='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5M17.5 17.5L19 19M19 5l-1.5 1.5M6.5 17.5L5 19"/></svg>';
const MOON='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M20 14a8 8 0 01-9.5-9.5A8 8 0 1020 14z"/></svg>';
const themeMeta=$('meta[name="color-scheme"]');
const sysThemeMQ=matchMedia('(prefers-color-scheme: light)');
function sysTheme(){return sysThemeMQ.matches?'light':'dark';}
function syncTheme(){
  const stored=(()=>{try{return localStorage.getItem('ic.theme')}catch(_){return null}})();
  const eff=(stored==='light'||stored==='dark')?stored:sysTheme();
  document.documentElement.dataset.theme=eff;
  if(themeMeta)themeMeta.content=(stored==='light'||stored==='dark')?stored:'light dark';
  $('#theme').innerHTML=eff==='dark'?SUN:MOON;
  $('#theme').title=eff==='dark'?'Switch to light theme':'Switch to dark theme';
}
syncTheme();
sysThemeMQ.addEventListener('change',syncTheme);
window.addEventListener('storage',e=>{if(e.key==='ic.theme')syncTheme()});
$('#theme').addEventListener('click',()=>{
  const next=(document.documentElement.dataset.theme||sysTheme())==='dark'?'light':'dark';
  try{
    if(next===sysTheme())localStorage.removeItem('ic.theme');
    else localStorage.setItem('ic.theme',next);
  }catch(_){}
  syncTheme();
});
$('#logout').addEventListener('click',async()=>{
  if(!await confirmDlg('Sign out','End this panel session?','Sign out',true))return;
  try{await post('/api/logout')}catch(e){}
  location.href='/login';
});

/* ============================== tabs & workbench rail ============================== */
// Same order as the rail, so digit shortcuts 1-9 and 0 (10th) match what the user sees.
// rail entries first (digits 1-7 follow the rail, 0 is Settings), then the pages under them
const TABS=['chat','images','engines','models','requests','agent','vitals','settings','server','strata','avalon','keyhole','maya','remote','hf'];
const RAIL_N=TABS.indexOf('settings');
// pages that live under a rail entry: the rail highlights the parent, a sub-tab strip picks the page
const TAB_PARENT={server:'engines',strata:'engines',avalon:'engines',keyhole:'engines',maya:'engines',remote:'engines',hf:'models'};
// 1-9 follow the rail; 0 is always Settings; tabs past the ninth have no digit.
const tabKey=i=>TABS[i]==='settings'?'0':i<RAIL_N?String(i+1):'';
const TAB_TITLES={chat:'Chat',images:'Images',engines:'Engines',models:'Models',requests:'Proxy',agent:'Optimizer',vitals:'Vitals',settings:'Settings',
  server:'llama.cpp',strata:'Strata',avalon:'Avalon',keyhole:'Keyhole',maya:'Maya',remote:'Remote engines',hf:'Downloads',home:'Home'};
let tab='models';
function closeNav(){document.body.classList.remove('nav-open')}
$('#mobmenu').addEventListener('click',()=>document.body.classList.toggle('nav-open'));
$('#railbackdrop').addEventListener('click',closeNav);
$('#railvitals').addEventListener('click',()=>setTab('vitals'));
function setTab(t){
  if(TABS.indexOf(t)<0)t='home';
  tab=t;localStorage.setItem('ic.tab',t);
  closeNav();
  $('#viewtitle').textContent=TAB_TITLES[t]||t;
  const parent=TAB_PARENT[t]||t;
  $$('.nav button').forEach(b=>{const sub=!!b.closest('.subtabs'),on=sub?b.dataset.t===t:b.dataset.t===parent;b.classList.toggle('on',on);
    if(on)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});
  const grp=$('#subtabs .subgrp[data-g="'+parent+'"]');
  $$('#subtabs .subgrp').forEach(g=>g.classList.toggle('hide',g!==grp));
  $('#subtabs').classList.toggle('hide',!grp);
  $$('main section').forEach(s=>s.classList.toggle('hide',s.id!=='t-'+t));
  if(t==='home')setTimeout(loadHome,0);
  if(t==='engines')setTimeout(()=>enDraw(true),0);   // after the whole script has run
  if(t==='server'){refreshLog();pollTelemetry();loadBenchmarks();loadEval();}
  if(t==='strata'){loadStrata();loadStrataProfiles();loadStrataPresets();loadStrataKey();pollStrataTelemetry();refreshStrataLog();}
  if(t==='avalon'){loadAvalon(true);loadAvalonAccess();}
  if(t==='keyhole')loadKeyhole(true);
  if(t==='maya'){loadMaya();refreshMayaLog();}
  if(t==='agent'){loadAgentAll();}
  if(t==='settings'){loadSettings();loadSetup();loadUpdates();tkLoad();}
  if(t==='vitals')refreshVitals();
  if(t==='images')igOnTab();
}
$$('.nav button').forEach(b=>{
  b.addEventListener('click',()=>setTab(b.dataset.t));
  const i=TABS.indexOf(b.dataset.t);
  if(i>=0&&tabKey(i)){const k=tabKey(i),nl=b.querySelector('.nl');
    b.title=(nl?nl.textContent:b.dataset.t)+' (press '+k+')';b.setAttribute('aria-keyshortcuts',k);}
});
// Open a folded section of a page and bring it into view.
function openSection(t,id){
  setTab(t);
  setTimeout(()=>{const el=$('#'+id);if(!el)return;for(let d=el;d;d=d.parentElement)if(d.tagName==='DETAILS')d.open=true;
    el.scrollIntoView({block:'start',behavior:'smooth'})},120);
}
$('#hdrstatus').addEventListener('click',()=>{
  const ct=chatTarget();
  if(ct)setTab(['avalon','keyhole','strata','maya'].includes(ct.src)?ct.src:'server');
  else if(ACTIVE)setTab('server');
  else if(AV&&AV.running)setTab('avalon');
  else if(KH&&KH.running)setTab('keyhole');
  else if(STRATA&&STRATA.running)setTab('strata');
  else if(MAYA&&MAYA.running)setTab('maya');
  else setTab('models');
});

/* ============================== models & launch modal ============================== */
let MODELS=[],MMP=[],ACTIVE=null,AV=null,KH=null,STRATA=null,MAYA=null,FILTER='all',SORT='smart',CAPS={},DEF_CTX=16384;
const SHX=new Set(); // expanded multi-shard groups
const STAR_ON='<svg viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.8"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>';
const STAR_OFF='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>';

async function loadModels(refresh){
  const d=await api('/api/models');
  MODELS=d.models||[];MMP=d.mmproj||[];CAPS=d.caps||{};DEF_CTX=d.default_ctx||16384;
  renderModels();
  loadEngineModels(refresh);
}
/* ---------- which engine runs what (Strata, Avalon, Keyhole, Maya) ---------- */
// ENG.by_path[library path] = {llama, engines:[entry]}; ENG.extra = models those engines have
// outside the library. Loaded after the list, since it asks the Strata CLI.
let ENG=null,MENGINE='';
const ENG_NAME={llama:'llama.cpp',strata:'Strata',avalon:'Avalon',keyhole:'Keyhole',maya:'Maya'};
async function loadEngineModels(refresh){
  try{ENG=await api('/api/models/engines'+(refresh===true?'?refresh=1':''))}
  catch(e){ENG=ENG||{by_path:{},extra:[],engines:{}};ENG.error=e.message}
  renderModels();
}
const engOf=m=>(ENG&&ENG.by_path&&ENG.by_path[m.path])||{llama:null,engines:[]};
// Strata names only a profile; the panel adds the form it launched, which is what a row carries.
const engRunning=x=>x.engine==='avalon'?!!(AV&&AV.running&&AV.model_path&&AV.model_path===x.path):x.engine==='keyhole'?!!(KH&&KH.running&&KH.model_path===x.path):x.engine==='maya'?!!(x.config&&MAYA&&MAYA.running&&MAYA.config_path===x.config)
  :x.engine==='strata'&&!x.refused&&!!(x.form&&STRATA&&STRATA.running&&STRATA.form)&&['family','model','model_path'].every(k=>String(x.form[k]||'').toLowerCase()===String(STRATA.form[k]||'').toLowerCase());
const engReady=x=>x.engine==='avalon'?AV.state==='ready':x.engine==='keyhole'?KH.state==='ready':x.engine==='maya'?MAYA.state==='ready':STRATA.health==='ready';
function engBtnText(x){return engRunning(x)?(engReady(x)?'Running in '+ENG_NAME[x.engine]:'Loading in '+ENG_NAME[x.engine]+'…'):x.state==='setup'?'Set up for '+ENG_NAME[x.engine]+'…':'Load in '+ENG_NAME[x.engine]}
// ref: "path|index" for a library row, "extra|index" for the list below it
function engBtnHtml(x,ref,primary){
  // a library row has no room for the reason: the button shows it
  if(x.refused&&!primary)return '<button type="button" class="btn xs ghost eng-btn" data-act="eng" data-eng="'+esc(ref)+'" title="Show why">'+ENG_NAME[x.engine]+' can\'t run this</button>';
  if(x.state==='off')return '<span class="mt eng-off">'+ENG_NAME[x.engine]+': '+esc(x.reason||'not available')+'</span>';
  const tip=x.note?' title="'+esc(x.note)+'"':x.config?' title="Config '+esc(x.detail||'')+(x.ctx?' · '+n0(x.ctx)+' ctx':'')+'"':'';
  return '<button type="button" class="btn xs'+(primary?' primary':' eng-btn')+'" data-act="eng" data-eng="'+esc(ref)+'"'+tip+(engRunning(x)?' disabled':'')+'>'+esc(engBtnText(x))+'</button>';
}
function renderEngineExtras(q){
  const all=(ENG&&ENG.extra)||[],st=(ENG&&ENG.engines&&ENG.engines.strata)||{};
  const list=all.map((x,i)=>({x,i})).filter(({x})=>(!MENGINE||x.engine===MENGINE)&&(!q||(x.name+' '+x.detail+' '+x.engine).toLowerCase().includes(q)));
  const errs=[ENG&&ENG.error?'Could not check which engines can run these models: '+ENG.error:'',st.error?'Strata could not list its models: '+st.error:''].filter(Boolean);
  $('#enginecard').classList.toggle('hide',!all.length&&!errs.length);
  $('#engineerr').textContent=errs.join(' ');$('#engineerr').classList.toggle('hide',!errs.length);
  $('#engineinfo').textContent=all.length+' model'+(all.length===1?'':'s');
  $('#enginelist').innerHTML=list.map(({x,i})=>'<div class="frow eng-row"><span class="eng-main"><b>'+esc(x.name)+'</b> <span class="tag">'+ENG_NAME[x.engine]+'</span>'
    +'<br><span class="hint">'+[esc(x.detail),x.size_h?esc(x.size_h):'',x.ctx?n0(x.ctx)+' ctx':''].filter(Boolean).join(' · ')+'</span></span>'
    +engBtnHtml(x,'extra|'+i,true)+'</div>').join('')||(all.length?'<div class="empty">None match this filter.</div>':'');
}
function engFind(ref){
  const k=ref.lastIndexOf('|'),key=ref.slice(0,k),i=+ref.slice(k+1);
  if(key==='extra'){const x=ENG.extra[i];return x&&{x,name:x.name}}
  const m=MODELS.find(y=>y.path===key),x=m&&engOf(m).engines[i];
  return x&&{x,name:m.name};
}
let ENG_SETUP=null;   // {path,name} of the Maya setup started from here, to offer Load when it ends
async function engLaunch(x,name,btn){
  if(btn){btn.disabled=true;btn.textContent='Starting…'}
  try{
    if(x.state==='setup'){
      if(!await confirmDlg('Set up for Maya','Maya prepares <b>'+esc(name)+'</b> once before it can load it: it builds its engine if needed and writes its own files next to the model. '
        +'This can take a few minutes or much longer. It does not download a model.<br><br>You can follow or cancel it in Settings › Engine setup.','Start setup',false))throw cancelled();
      await withConflictRetry(()=>post('/api/maya/setup',{path:x.path,confirm:true}));
      ENG_SETUP={path:x.path,name};
      toast('Setting up '+name+' for Maya','ok',8000,{actions:[{label:'Follow',run:()=>setTab('settings')}]});
      await loadSetup();
    }else if(x.engine==='strata')await stLaunchConfirm(x.form,null,name);
    else if(x.engine==='avalon')await avLaunchPack(x.path,name,x.profile,x.note);
    else if(x.engine==='keyhole')await khLaunch(x.path,name,null,x.note);
    else await mayaLaunch(x.config,name);
  }catch(e){if(!e.cancelled)toast((x.state==='setup'?'Maya setup':ENG_NAME[x.engine]+' start')+' failed: '+e.message,'err',15000)}
  await pollEngines(true);renderModels();   // redraws the button too
}
async function avLaunchPack(path,name,profile,note){
  if(AV&&AV.running&&!await confirmDlg('Replace the Avalon model','Stop Avalon'+(AV.model?' (<b>'+esc(String(AV.model).split('/').pop())+'</b>)':'')+' and load <b>'+esc(name)+'</b>?<br><br>Requests in flight are interrupted.','Stop & load',true))throw cancelled();
  const prof=profile||ASEL||'flagship';   // a model other than Flash-Next brings its own
  await withConflictRetry(()=>post('/api/avalon/start',{profile:prof,model:path}));   // reselects the old pack if this fails
  AV_TGT_SIG='';
  toast('Avalon is loading '+name+' ('+((ALIST||[]).find(p=>p.key===prof)||{label:prof}).label+')'+(note?'. '+note:''),'ok',6000,{actions:[{label:'Open Avalon',run:()=>setTab('avalon')}]});
}
async function khLaunch(path,name,ctx,note,fast){
  if(KH&&KH.running&&!await confirmDlg('Replace the Keyhole model','Stop Keyhole (<b>'+esc(KH.model)+'</b>) and load <b>'+esc(name)+'</b>?<br><br>Requests in flight are interrupted.','Stop & load',true))throw cancelled();
  KH=await withConflictRetry(()=>post('/api/keyhole/start',{model:path,ctx,fast}));
  toast('Keyhole is loading '+name+(note?'. '+note:''),'ok',6000,{actions:[{label:'Open Keyhole',run:()=>setTab('keyhole')}]});
}
async function mayaLaunch(config,name){
  const sw=!!(MAYA&&MAYA.running);
  if(sw){
    if(!await confirmDlg('Switch Maya','Stop <b>'+esc(MAYA.model_name||'the running model')+'</b> and start <b>'+esc(name)+'</b>?','Switch',true))throw cancelled();
    USER_STOP_AT=Date.now();
  }
  await withConflictRetry(()=>post(sw?'/api/maya/switch':'/api/maya/start',{config}));
  toast('Maya is loading '+name+'. Large models take a few minutes.','ok',6000,{actions:[{label:'Open Maya',run:()=>setTab('maya')}]});
}
// Swap-to-fit: the same verdict as vram_stack.fit_plan, recomputed from the live VRAM stack
// so the badges follow the GPU without reloading the model list.
function fitLive(need){
  const d=typeof VS!=='undefined'&&VS.data,g=d&&d.gpus&&d.gpus[0];
  if(!g||!(need>0))return null;
  const segs=g.segments||[],rep=segs.filter(s=>s.evict==='llama');
  const avail=g.total_mb-(d.reserve_mb||512)-g.used_mb+rep.reduce((a,s)=>a+s.used_mb,0);
  const out={need_mb:Math.round(need),avail_mb:Math.max(0,Math.round(avail)),gpu:g.name,replaces:rep.map(s=>s.detail||s.label)};
  if(need<=avail)return Object.assign(out,{status:'now'});
  let got=avail;const pick=[];
  for(const s of segs.filter(s=>s.evict&&s.evict!=='llama').sort((a,b)=>b.used_mb-a.used_mb)){if(got>=need)break;pick.push({target:s.evict,label:s.label,mb:s.used_mb});got+=s.used_mb}
  if(got>=need)return Object.assign(out,{status:'evict',release:pick,short_mb:Math.round(need-avail)});
  return Object.assign(out,{status:'no',short_mb:Math.round(need-got),max_mb:Math.max(0,Math.round(got))});
}
const gbs=mb=>(mb/1024).toFixed(1)+' GB';
function fitLiveText(l){
  if(!l)return '';
  if(l.status==='now')return 'Fits now'+(l.replaces.length?' · replaces loaded':'');
  if(l.status==='evict')return 'Needs +'+gbs(l.short_mb)+' · releases '+l.release.map(x=>x.label).join(', ');
  return 'Too big · short '+gbs(l.short_mb);
}
function fitLiveHtml(l){
  if(!l)return '';
  const tone=l.status==='now'?'ok':l.status==='evict'?'warn':'err';
  return '<span class="tag '+tone+' fit-livetag" title="'+esc('Needs '+gbs(l.need_mb)+' on '+l.gpu+'; '+gbs(l.avail_mb)+' available now'+(l.replaces.length?' (replacing '+l.replaces.join(', ')+')':'')+(l.status==='evict'?'. Loading releases '+l.release.map(x=>x.label+' ('+gbs(x.mb)+')').join(', ')+' first.':l.status==='no'?'. Choose a shorter conversation length under Tune.':''))+'">'+esc(fitLiveText(l))+'</span>';
}
function fitLiveRefresh(){$$('.fit-live[data-need]').forEach(el=>{const l=fitLive(+el.dataset.need);if(l)el.innerHTML=fitLiveHtml(l)})}
function fitCellHtml(fit){
  if(!fit)return '<div class="fitbox fitc"><span class="hint">no estimate</span></div>';
  const tot=Math.max(1,fit.usable_mb||fit.budget_mb||1);
  const wPct=Math.min(100,Math.round(100*(fit.weights_vram_mb||0)/tot));
  const kvPct=Math.min(100-wPct,Math.round(100*(fit.kv_vram_mb||0)/tot));
  const cPct=Math.min(100-wPct-kvPct,Math.round(100*(fit.compute_mb||0)/tot));
  const tone=fit.status==='fit'?'ok':fit.status==='tight'?'warn':'err';
  const live=fit.live!==undefined;
  return '<div class="fitbox fitc" title="Weights '+n0(fit.weights_vram_mb)+' MB · KV '+n0(fit.kv_vram_mb)+' MB · compute '+n0(fit.compute_mb)+' MB'
      +(fit.ram_offload_mb>0?' · RAM '+(fit.ram_offload_mb/1024).toFixed(1)+' GB':'')+' · '+fit.pct+'% of '+n0(fit.usable_mb||fit.budget_mb)+' MB usable ('+esc(fit.budget_source)+')">'
    +'<div class="fitc-top"><span class="num">'+(fit.vram_used_mb/1024).toFixed(1)+' GB</span>'
    +'<div class="meter thin '+(tone==='ok'?'':tone)+'"><i style="width:'+wPct+'%"></i><i class="kv" style="width:'+kvPct+'%"></i><i class="cmp" style="width:'+cPct+'%"></i></div></div>'
    +(live?'<div class="fit-live" data-need="'+(fit.vram_used_mb||0)+'">'+fitLiveHtml(fit.live)+'</div>'
      :'<span class="tag '+tone+'">'+(fit.status==='fit'?'Fits':fit.status==='tight'?'Tight':'Exceeds')+'</span>')+'</div>';
}
const MCOLS='<div class="mhead" aria-hidden="true"><span></span><span>Model</span><span>Quant</span><span>Size</span><span>VRAM · fit</span><span>Speed</span><span></span></div>';
function modelRow(m,i){
  const running=ACTIVE&&ACTIVE.model===m.path;
  const savedP=(m.saved_profile&&m.saved_profile.preset)||'auto';
  // quiet meta line: plain text, colour only where it carries meaning
  const meta=[];
  meta.push(m.arch&&m.arch!=='?'?esc(m.arch):'<span title="Architecture not found in the GGUF header">unknown arch</span>');
  if(m.params)meta.push(esc(m.params));
  if(m.moe)meta.push('MoE'+(m.experts?' '+m.experts+'×':''));
  if(m.vl||m.mmproj)meta.push('<span title="Can look at images">vision</span>');
  if(m.ctx_len)meta.push(n0(m.ctx_len)+' ctx');
  if(m.imatrix)meta.push('imatrix');
  const tags=meta.map(x=>'<span class="mt">'+x+'</span>');
  if(m.saved_profile)tags.push('<span class="mt" title="Custom launch profile saved">tuned</span>');
  if(running)tags.push('<span class="tag ok">loaded</span>');
  const sh=m.shards&&m.shards.length>1;
  const chev=SHX.has(m.path)
    ?'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M6 9l6 6 6-6"/></svg>'
    :'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M9 6l6 6-6 6"/></svg>';
  // other engines: the first one that can start leads when this llama.cpp build cannot read the model
  // Avalon runs most GGUFs, so for anything but its own family its button waits in the ⋯ menu
  const eng=engOf(m),quiet=x=>x.engine==='avalon'&&x.profile&&eng.llama!==false&&!engRunning(x),can=st=>eng.engines.findIndex(x=>x.state===st),lead=eng.llama!==false?-1:can('ready')>=0?can('ready'):can('setup');
  if(eng.llama===false)tags.push('<span class="tag warn" title="The configured llama-server does not list the architecture '+esc(m.arch)+'. A newer build may.">not in this llama.cpp build</span>');
  eng.engines.forEach((x,k)=>{if(k!==lead&&!quiet(x)&&(x.state!=='off'||eng.llama===false||x.config||x.refused))tags.push(engBtnHtml(x,m.path+'|'+k))});
  if(sh)tags.push('<button class="btn xs ghost" data-act="shards" title="Show individual shard files">'+chev+' '+m.shards.length+' shards</button>');
  const tps=m.bench&&m.bench.gen_tps;
  return '<div class="mrow'+(running?' run':'')+'" data-i="'+i+'" data-path="'+esc(m.path)+'" data-name="'+esc(m.name)+'" data-size="'+esc(m.size_h)+'"'+(sh?' data-shards="'+m.shards.length+'"':'')+'>'
    +'<button class="pinbtn'+(m.pinned?' on':'')+'" data-act="pin" title="'+(m.pinned?'Unpin model':'Pin model to top')+'" aria-label="Pin '+esc(m.name)+'">'+(m.pinned?STAR_ON:STAR_OFF)+'</button>'
    +'<div class="mname"><div class="nm" title="'+esc(m.path)+'"><span>'+esc(m.name)+'</span></div>'
    +'<div class="tags">'+tags.join('')+'</div></div>'
    +'<span class="num mq">'+esc(m.quant)+'</span>'
    +'<span class="num ms">'+esc(m.size_h)+'</span>'
    +fitCellHtml(eng.llama===false?null:m.fit)   // the estimate is llama.cpp's: wrong for a model it cannot load
    +'<span class="num mspd" title="'+(tps?'Last benchmark':'Not benchmarked yet')+'">'+(tps?esc(tps)+' t/s':'—')+'</span>'
    +'<div class="acts">'
    +(lead>=0?engBtnHtml(eng.engines[lead],m.path+'|'+lead,true)
      :'<button class="btn primary xs" data-act="start">'+(running?'Reload':'Load')+'</button>')
    +'<button class="btn xs" data-act="tune" title="See and change the settings before starting">Tune…</button>'
    +'<details class="rowmenu"><summary class="btn xs ghost" title="More" aria-label="More actions for '+esc(m.name)+'">⋯</summary><div class="rowmenu-pop">'
    +'<label class="rm-lbl">Where it runs<select data-preset aria-label="Preset for '+esc(m.name)+'">'
    +['auto|Automatic','dense-gpu|Graphics card','moe-split|Graphics card + normal memory','vision|Graphics card, with images',
      'igpu-full|Integrated graphics','igpu-vision|Integrated graphics, with images','cpu-only|Processor only']
      .map(o=>{const p=o.split('|');return '<option value="'+p[0]+'"'+(p[0]===savedP?' selected':'')+'>'+p[1]+'</option>'}).join('')
    +'</select></label>'
    +eng.engines.map((x,k)=>quiet(x)&&x.state==='ready'?engBtnHtml(x,m.path+'|'+k):'').join('')
    +'<button class="btn xs" data-act="copy" title="'+esc(m.path)+'">Copy path</button>'
    +'<button class="btn xs danger" data-act="del" title="'+(sh?'Delete all shard files of this pack':'Delete model file')+'">Delete…</button></div></details></div></div>';
}
function shardListHtml(m){
  if(!(m.shards&&m.shards.length>1&&SHX.has(m.path)))return '';
  return '<div class="shardlist">'+m.shards.map(s=>
    '<div class="shrow" data-shardpath="'+esc(s.path)+'" title="Click to copy path"><code>'+esc(s.name)+'</code><span class="hint">'+gib(s.size)+'</span></div>'
  ).join('')+'</div>';
}
function renderModels(){
  const q=$('#msearch').value.trim().toLowerCase();
  let list=MODELS.filter(m=>{
    if(FILTER==='pin'&&!m.pinned)return false;
    if(FILTER==='recent'&&!m.last_used)return false;
    if(FILTER==='fit'&&(!m.fit||m.fit.status==='overflow'))return false;
    if(FILTER==='moe'&&!m.moe)return false;
    if(FILTER==='vl'&&!m.vl&&!m.mmproj)return false;
    if(FILTER==='run'&&!(ACTIVE&&ACTIVE.model===m.path)&&!engOf(m).engines.some(engRunning))return false;
    if(MENGINE&&(MENGINE==='llama'?engOf(m).llama===false:!engOf(m).engines.some(x=>x.engine===MENGINE&&!x.refused)))return false;
    if(q&&!(m.name+' '+m.arch+' '+m.quant+' '+(m.params||'')).toLowerCase().includes(q))return false;
    return true;
  });
  const by={
    smart:(a,b)=>(Number(!!b.pinned)-Number(!!a.pinned))||((b.last_used||0)-(a.last_used||0))||a.name.localeCompare(b.name),
    name:(a,b)=>a.name.localeCompare(b.name),
    size:(a,b)=>b.size-a.size,
    small:(a,b)=>a.size-b.size,
    speed:(a,b)=>((b.bench&&b.bench.gen_tps)||0)-((a.bench&&a.bench.gen_tps)||0),
    arch:(a,b)=>a.arch.localeCompare(b.arch)||a.name.localeCompare(b.name)
  }[SORT]||((a,b)=>a.name.localeCompare(b.name));
  list=list.slice().sort(by);
  renderEngineExtras(q);
  const bytes=MODELS.reduce((s,m)=>s+m.size,0);
  $('#libinfo').textContent=MODELS.length+' models · '+gib(bytes)+(MMP.length?' · '+MMP.length+' mmproj':'');
  if($('#nb-models'))$('#nb-models').textContent=String(MODELS.length);
  if(MODELS[0]&&MODELS[0].fit){
    const f=MODELS[0].fit;
    $('#vramchip').textContent=f.budget_source+': '+((f.usable_mb||f.budget_mb)/1024).toFixed(1)+' GB usable';
  }
  if(!list.length){
    $('#modellist').innerHTML='<div class="empty"><b>'+(MODELS.length?'No model matches this filter':'No GGUF models found')+'</b>'
      +(MODELS.length?'Clear the filter or press Rescan.':'<p>Quick setup finds one that suits this computer.</p><button type="button" class="btn primary sm" data-goto="home">Set one up for me</button> <button type="button" class="btn sm" data-goto="hf">Search Hugging Face</button>')+'</div>';
    return;
  }
  $('#modellist').innerHTML=MCOLS+list.map(m=>modelRow(m,MODELS.indexOf(m))+shardListHtml(m)).join('');
}
$('#msearch').addEventListener('input',renderModels);
$('#msort').addEventListener('change',e=>{SORT=e.target.value;renderModels()});
$('#mengine').addEventListener('change',e=>{MENGINE=e.target.value;renderModels()});
$('#enginelist').addEventListener('click',e=>{const b=e.target.closest('[data-eng]'),f=b&&engFind(b.dataset.eng);if(f)engLaunch(f.x,f.name,b)});
$('#mfilter').addEventListener('change',e=>{FILTER=e.target.value;renderModels()});
$('#rescan').addEventListener('click',async()=>{
  const b=$('#rescan');b.disabled=true;
  try{await loadModels(true);toast('Library rescanned — '+MODELS.length+' models','ok',2200)}
  catch(e){toast('Scan failed: '+e.message,'err')}
  b.disabled=false;
});
// row "⋯" menus: one open at a time, closed by an outside click, Esc or an action
document.addEventListener('click',e=>{$$('details.rowmenu[open]').forEach(d=>{if(!d.contains(e.target)||e.target.closest('.rowmenu-pop button'))d.open=false})});
$('#modellist').addEventListener('keydown',e=>{if(e.key==='Escape')$$('#modellist details.rowmenu[open]').forEach(d=>{d.open=false;d.querySelector('summary').focus()})});
$('#modellist').addEventListener('toggle',e=>{if(e.target.open)$$('#modellist details.rowmenu[open]').forEach(d=>{if(d!==e.target)d.open=false})},true);
$('#modellist').addEventListener('click',async e=>{
  const go=e.target.closest('[data-goto]');if(go)return setTab(go.dataset.goto);
  const shr=e.target.closest('.shrow');
  if(shr)return copy(shr.dataset.shardpath,'Shard path');
  const b=e.target.closest('[data-act]');if(!b)return;
  const row=b.closest('.mrow');const path=row.dataset.path;
  const m=MODELS.find(x=>x.path===path);
  if(b.dataset.act==='shards'){
    SHX.has(path)?SHX.delete(path):SHX.add(path);
    renderModels();return;
  }
  if(b.dataset.act==='pin'){
    try{const r=await post('/api/models/pin',{path,pinned:!(m&&m.pinned)});
      if(m)m.pinned=r.pinned;renderModels();}catch(err){toast('Pin failed: '+err.message,'err')}
    return;
  }
  if(b.dataset.act==='copy')return copy(path,'Path');
  if(b.dataset.act==='eng'){const f=engFind(b.dataset.eng);
    if(f&&f.x.refused)toast(ENG_NAME[f.x.engine]+' can\'t run '+f.name+': '+f.x.reason,'warn',15000);
    else if(f)engLaunch(f.x,f.name,b);
    return}
  if(b.dataset.act==='tune'){if(m)openLaunchModal(m);return;}
  if(b.dataset.act==='del'){
    const ns=row.dataset.shards;
    const what=ns?('<b>'+ns+' shard files</b> of'):('the file');
    if(!await confirmDlg('Delete model',what+' <b>'+esc(row.dataset.name)+'</b> ('+esc(row.dataset.size)+')<br><code>'
      +esc(path)+(ns?'<br><span class="hint">…and '+(ns-1)+' more shards of this pack</span>':'')+'</code><br><br>This permanently removes '+(ns?'them all':'it')+' from disk.','Delete',true))return;
    b.disabled=true;
    try{const d=await post('/api/models/delete',{path});
      toast('Deleted · '+d.freed_h+' freed','ok');await loadModels()}
    catch(err){toast('Delete failed: '+err.message,'err');b.disabled=false}
    return;
  }
  const sel=row.querySelector('[data-preset]');
  const body=launchBody(m||{path},sel?sel.value:'');
  b.disabled=true;const old=b.textContent;b.textContent='Starting…';
  try{await launchWithConflictRetry(body,row.dataset.name);
    toast('Loading '+row.dataset.name+'…','ok');await pollStatus(true);await loadModels()}
  catch(err){if(!err.cancelled)toast('Start failed: '+err.message,'err',12000)}
  b.disabled=false;b.textContent=old;
});

/* ---------- Launch & Config Optimizer Modal ---------- */
let LD_MODEL=null,LD_TIMER=null,LD_NEED=0;
function getLaunchForm(){
  return {
    model:LD_MODEL?LD_MODEL.path:'',
    preset:$('#ld-preset').value,
    ctx:Number($('#ld-ctx').value)||16384,
    ngl:Number($('#ld-ngl').value),
    threads:Number($('#ld-threads').value)||0,
    fa:$('#ld-fa').value,
    ctk:$('#ld-ctk').value,
    ctv:$('#ld-ctv').value,
    parallel:Number($('#ld-parallel').value)||1,
    batch:Number($('#ld-batch').value)||2048,
    ubatch:Number($('#ld-ubatch').value)||512,
    ncmoe:Number($('#ld-ncmoe').value)||0,
    mlock:$('#ld-mlock').checked,
    no_mmap:$('#ld-nommap').checked,
    draft:$('#ld-draft').value.trim(),
    draft_max:Number($('#ld-draftmax').value)||16,
    draft_min:Number($('#ld-draftmin').value)||0,
    ot:$('#ld-ot').value.trim(),
    tensor_split:$('#ld-tsplit').value.trim(),
    tbatch:Number($('#ld-tbatch').value)||null,
    keep:Number($('#ld-keep').value)||null,
    jinja:$('#ld-jinja').value,
    extra_args:$('#ld-extra').value.trim(),
    rpc:!$('#ld-rpc-field').classList.contains('hide')&&$('#ld-rpc').checked,
    save_profile:true
  };
}
function applyLaunchForm(p){
  const maxBlocks=(LD_MODEL&&LD_MODEL.blocks)||99;
  $('#ld-ngl').max=Math.max(99,maxBlocks);
  $('#ld-preset').value=p.preset||'auto';
  const ctx=p.ctx||DEF_CTX||16384;
  $('#ld-ctx').value=ctx;$('#ld-ctx-val').textContent=n0(ctx);
  const ngl=p.ngl!=null&&p.ngl>=0?p.ngl:99;
  $('#ld-ngl').value=ngl;$('#ld-ngl-val').textContent=ngl>=99?'99 (all)':String(ngl);
  $('#ld-threads').value=p.threads||0;
  $('#ld-fa').value=p.fa||'auto';
  $('#ld-ctk').value=p.ctk||'f16';
  $('#ld-ctv').value=p.ctv||'f16';
  $('#ld-parallel').value=String(p.parallel||1);
  $('#ld-batch').value=p.batch||2048;
  $('#ld-ubatch').value=p.ubatch||512;
  $('#ld-ncmoe').value=p.ncmoe||0;
  $('#ld-mlock').checked=!!p.mlock;
  $('#ld-nommap').checked=!!p.no_mmap;
  $('#ld-draft').value=p.draft||'';
  $('#ld-draftmax').value=p.draft_max||16;
  $('#ld-draftmin').value=p.draft_min||0;
  $('#ld-ot').value=p.ot||'';
  $('#ld-tsplit').value=p.tensor_split||'';
  $('#ld-tbatch').value=p.tbatch||0;
  $('#ld-keep').value=p.keep||0;
  $('#ld-jinja').value=p.jinja||'on';
  $('#ld-extra').value=p.extra_args||'';
  $('#ld-ncmoe-wrap').classList.toggle('hide',!(LD_MODEL&&LD_MODEL.moe));
  $('#ld-draft-wrap').classList.toggle('hide',!CAPS.draft);
  $('#ld-draftmax-wrap').classList.toggle('hide',!CAPS.draft);
}
let LD_SEQ=0;
async function updateLaunchPreview(){
  if(!LD_MODEL)return;
  const f=getLaunchForm();
  $('#ld-ctx-val').textContent=n0(f.ctx);
  $('#ld-ngl-val').textContent=f.ngl>=99?'99 (all)':String(f.ngl);
  const seq=++LD_SEQ;  // slider drags fire many requests; only the newest may paint
  try{
    const r=await post('/api/models/fit',f);
    if(seq!==LD_SEQ)return;
    const fit=r.fit||{};LD_NEED=fit.vram_used_mb||0;
    const tone=fit.status==='fit'?'ok':fit.status==='tight'?'warn':'err';
    const b=$('#ld-fit-badge');
    b.className='tag '+tone;
    b.textContent=fit.label+' · '+n0(fit.vram_used_mb)+' / '+n0(fit.usable_mb||fit.budget_mb)+' MB ('+fit.pct+'%)';
    const tot=Math.max(1,fit.usable_mb||fit.budget_mb||1);
    const wPct=Math.min(100,Math.round(100*(fit.weights_vram_mb||0)/tot));
    const kvPct=Math.min(100-wPct,Math.round(100*(fit.kv_vram_mb||0)/tot));
    const cPct=Math.min(100-wPct-kvPct,Math.round(100*(fit.compute_mb||0)/tot));
    const m=$('#ld-fit-meter');
    m.className='meter '+(tone==='ok'?'':tone);
    m.innerHTML='<i style="width:'+wPct+'%"></i><i class="kv" style="width:'+kvPct+'%"></i><i class="cmp" style="width:'+cPct+'%"></i>';
    $('#ld-fit-breakdown').innerHTML=[
      '<span class="tag">Model: <b>'+n0(fit.weights_vram_mb)+' MB</b></span>',
      '<span class="tag warn">Conversation: <b>'+n0(fit.kv_vram_mb)+' MB</b></span>',
      '<span class="tag ok">Working space: <b>'+n0(fit.compute_mb)+' MB</b></span>',
      fit.ram_offload_mb>0?'<span class="tag mut">In normal memory: <b>'+n0(fit.ram_offload_mb)+' MB</b></span>':''
    ].filter(Boolean).join('');
    $('#ld-cmd').textContent=r.cmd||'';
  }catch(e){
    if(seq!==LD_SEQ)return;
    const b=$('#ld-fit-badge');
    b.className='tag err';b.textContent='estimate failed: '+e.message;
  }
}
// Per-model draft of the launch form, so closing the dialog (Esc, Cancel, a stray tap)
// does not throw away edits; cleared once the launch is accepted.
const ldDraftKey=p=>'ic.ld.'+p;
function saveLaunchDraft(){
  if(!LD_MODEL)return;
  try{sessionStorage.setItem(ldDraftKey(LD_MODEL.path),JSON.stringify(getLaunchForm()))}catch(_){}
}
function loadLaunchDraft(p){
  try{const v=sessionStorage.getItem(ldDraftKey(p));return v?JSON.parse(v):null}catch(_){return null}
}
function clearLaunchDraft(p){try{sessionStorage.removeItem(ldDraftKey(p))}catch(_){}}
function schedLaunchPreview(){
  saveLaunchDraft();
  if(LD_TIMER)clearTimeout(LD_TIMER);
  LD_TIMER=setTimeout(updateLaunchPreview,90);
}
function openLaunchModal(m){
  LD_MODEL=m;LD_NEED=0;
  $('#ld-title').textContent=m.name;
  $('#ld-opt').value='';$('#ld-opt-notes').innerHTML='<span class="hint">These are the settings you last used with this model. Pick what matters most to have new ones worked out.</span>';
  const draft=loadLaunchDraft(m.path);
  const base=draft||m.saved_profile||{preset:'auto',ctx:DEF_CTX,ngl:99,fa:'auto',ctk:'f16',ctv:'f16',parallel:1,batch:2048,ubatch:512};
  applyLaunchForm(base);
  if(draft)$('#ld-opt-notes').innerHTML='<span class="tag acc">Restored your unsaved edits</span> <button type="button" class="btn xs" id="ld-discard">Discard edits</button>';
  const dir=m.path.replace(/\/[^/]+$/,'/');
  const cands=MODELS.filter(x=>x.path.startsWith(dir)&&x.path!==m.path
              &&/mtp|draft/i.test(x.name)&&!/mmproj/i.test(x.name));
  $('#draftlist').innerHTML=cands.map(x=>'<option value="'+esc(x.path)+'">'+esc(x.name)+'</option>').join('');
  if(!$('#ld-draft').value&&CAPS.draft&&cands.length)$('#ld-draft').value=cands[0].path;
  $('#launchdlg').showModal();
  if(!draft&&!m.saved_profile)ldOptimize('balanced');   // first time: start from good settings
  else updateLaunchPreview();
}
$$('#launchdlg input, #launchdlg select').forEach(el=>el.addEventListener('input',schedLaunchPreview));
/* ---------- load guards: confirm replacing a running model, stop-and-retry on VRAM conflicts ---------- */
const CONFLICT_STOPS=[
  [/stop maya first/i,'Maya','/api/maya/stop'],
  [/stop avalon( first)?/i,'Avalon','/api/avalon/stop'],
  [/stop keyhole first/i,'Keyhole','/api/keyhole/stop'],
  [/stop strata first/i,'Strata','/api/strata/stop'],
  [/stop the llama\.cpp server first/i,'the llama.cpp server','/api/server/stop'],
];
function cancelled(){const e=new Error('cancelled');e.cancelled=true;return e}
async function withConflictRetry(run){
  try{return await run()}
  catch(e){
    if(/^GPU memory is held by/i.test(e.message||''))return releaseAndRetry(e,run);
    const c=CONFLICT_STOPS.find(x=>x[0].test(e.message||''));
    if(!c)throw e;
    if(!await confirmDlg('GPU in use',esc(e.message)+'<br><br>Stop '+esc(c[1])+' and retry?','Stop '+c[1]+' & retry',true))throw cancelled();
    USER_STOP_AT=Date.now();
    try{await post(c[2],{})}catch(e2){throw new Error('could not stop '+c[1]+': '+e2.message)}
    await new Promise(r=>setTimeout(r,1500));  // let the engine release VRAM before retrying
    return await run();
  }
}
// Held by something other than an engine (ComfyUI): release what the panel can, then retry.
async function releaseAndRetry(err,run){
  let segs=[];try{const g=(await api('/api/vram?refresh=1')).gpus[0];segs=(g&&g.segments||[]).filter(s=>s.evict)}catch(_){}
  if(!segs.length)throw err;
  if(!await confirmDlg('GPU in use',esc(err.message)+'<br><br>Release '+segs.map(s=>'<b>'+esc(s.label)+'</b> ('+gbs(s.used_mb)+')').join(', ')+' and retry?','Release & retry',true))throw cancelled();
  for(const s of segs){
    const r=await post('/api/vram/evict',{target:s.evict});
    if(r.scheduled){toast(r.note+'. Try again once it has restarted.','warn',12000);throw cancelled()}
  }
  await new Promise(r=>setTimeout(r,1500));vsLoad(true);
  return run();
}
// Saved settings win. A model without any gets the advisor's: `auto` is resolved right before the
// launch, once anything that had to release memory has done so.
function launchBody(m,preset){
  const saved=m.saved_profile;
  if(saved)return Object.assign({},saved,{model:m.path,preset:preset||saved.preset||'auto'});
  return {model:m.path,preset:preset||'auto',auto:!preset||preset==='auto'};
}
async function resolveAuto(body){
  try{const r=await post('/api/models/optimize',{path:body.model,target:'balanced'});return Object.assign({},r.recommended,{model:body.model})}
  catch(e){return {model:body.model,preset:'auto'}}
}
async function launchWithConflictRetry(body,name){
  // swap to fit: release what must go first (ComfyUI keeps queued renders: it restarts after them)
  const m=(typeof MODELS!=='undefined'?MODELS:[]).find(x=>x.path===body.model);
  const need=(LD_MODEL&&LD_MODEL.path===body.model&&LD_NEED)||(m&&m.fit&&m.fit.vram_used_mb)||0;
  const nm=name||String(body.model).split('/').pop();
  let replaceOk=false;
  if(need&&!/^igpu/.test(body.preset||(m&&m.fit&&m.fit.preset_resolved)||'')){
    let l=null;try{l=(await api('/api/vram/fit?need_mb='+Math.round(need))).fit}catch(_){}
    const rep=ACTIVE&&ACTIVE.model&&ACTIVE.model!==body.model?'<br>It replaces <b>'+esc(ACTIVE.alias||ACTIVE.model)+'</b>.':'';
    if(l&&l.status==='evict'){
      if(!await confirmDlg('Make room for '+nm,'<b>'+esc(nm)+'</b> needs '+gbs(l.need_mb)+'; '+gbs(l.avail_mb)+' is available on '+esc(l.gpu)+'.<br>Release '
        +l.release.map(x=>'<b>'+esc(x.label)+'</b> ('+gbs(x.mb)+')').join(', ')+' first, then load?'+rep,'Release & load',true))throw cancelled();
      for(const x of l.release){
        const r=await post('/api/vram/evict',{target:x.target});
        if(r.scheduled){toast(r.note+'. Load again once it has restarted.','warn',12000);throw cancelled()}
      }
      await new Promise(r=>setTimeout(r,1500));vsLoad(true);replaceOk=true;
    }else if(l&&l.status==='no'){
      if(!await confirmDlg('Probably too big','<b>'+esc(nm)+'</b> needs '+gbs(l.need_mb)+', but at most '+gbs(l.max_mb)+' can be freed on '+esc(l.gpu)+'.<br>It may fail to load or spill to system RAM. Under Tune you can choose a shorter conversation length.'+rep,'Load anyway',true))throw cancelled();
      replaceOk=true;
    }
  }
  if(!replaceOk&&ACTIVE&&ACTIVE.model&&ACTIVE.model!==body.model){
    const up=ACTIVE.uptime?' (up '+fmtUp(ACTIVE.uptime)+')':'';
    if(!await confirmDlg('Replace running model','Unload <b>'+esc(ACTIVE.alias||ACTIVE.model)+'</b>'+esc(up)
      +' and load <b>'+esc(name||String(body.model).split('/').pop())+'</b>?<br><br>Requests in flight on the current model are interrupted.','Unload & load',true))throw cancelled();
  }
  if(body.auto)body=await resolveAuto(body);
  return withConflictRetry(()=>post('/api/server/start',body));
}
async function ldOptimize(target){
  if(!LD_MODEL)return;
  const m=LD_MODEL;
  $('#ld-opt').value=target;$('#ld-opt-notes').innerHTML='<span class="hint">Working out the best settings…</span>';
  try{
    const r=await post('/api/models/optimize',{path:m.path,target});
    if(LD_MODEL!==m)return;
    applyLaunchForm(r.recommended||{});
    saveLaunchDraft();
    $('#ld-opt-notes').innerHTML=plainAdviceHtml(r.plain)+techHtml(r.notes);
    $('#ld-cmd').textContent=r.cmd||'';
    updateLaunchPreview();
  }catch(e){$('#ld-opt').value='';$('#ld-opt-notes').innerHTML='';updateLaunchPreview();toast('Could not work out settings: '+e.message,'err')}
}
$('#ld-opt').addEventListener('change',e=>{if(e.target.value)ldOptimize(e.target.value)});
$('#ld-ctxpick').addEventListener('change',e=>{if(e.target.value){$('#ld-ctx').value=e.target.value;e.target.value='';schedLaunchPreview()}});
$('#ld-copycmd').addEventListener('click',()=>copy($('#ld-cmd').textContent,'CLI command'));
$('#ld-opt-notes').addEventListener('click',e=>{
  if(!e.target.closest('#ld-discard')||!LD_MODEL)return;
  const m=LD_MODEL;clearLaunchDraft(m.path);openLaunchModal(m);
});
$('#ld-launch').addEventListener('click',async()=>{
  if(!LD_MODEL)return;
  const btn=$('#ld-launch');btn.disabled=true;btn.textContent='Launching…';
  try{
    await launchWithConflictRetry(getLaunchForm(),LD_MODEL.name);
    clearLaunchDraft(LD_MODEL.path);
    $('#launchdlg').close();
    toast('Launching '+LD_MODEL.name+'…','ok');
    await pollStatus(true);await loadModels();
  }catch(e){if(!e.cancelled)toast('Launch failed: '+e.message,'err',10000)}
  btn.disabled=false;btn.textContent='Save and start';
});
$('#srvtune').addEventListener('click',()=>{
  const m=ACTIVE&&MODELS.find(x=>x.path===ACTIVE.model);
  if(m)openLaunchModal(m);
  else if(MODELS[0])openLaunchModal(MODELS[0]);
  else toast('No models in library','warn');
});

/* ============================== model server host (0.0.0.0 toggle) ============================== */
let MODEL_HOST_STATE={host:'127.0.0.1',lan:false,ip:'127.0.0.1',needs_restart:[],running:{}};
function drawModelHost(){
  const on=!!MODEL_HOST_STATE.lan;
  const host=MODEL_HOST_STATE.host||'127.0.0.1';
  const ip=MODEL_HOST_STATE.ip||'127.0.0.1';
  const tip=on
    ?('Other devices on your network can use your models (0.0.0.0, LAN address '+ip+'). Click to allow only this computer (127.0.0.1).')
    :'Only this computer can use your models (127.0.0.1). Click to let other devices on your network use them (0.0.0.0).';
  for(const [id,wrap] of [['#hdrhost','#hdrhostwrap'],['#srvhost','#srvhostwrap'],['#stratahost','#stratahostwrap']]){
    const inp=$(id),w=$(wrap);
    if(inp)inp.checked=on;
    if(w){w.classList.toggle('on',on);w.title=tip;}
  }
  $('#hdrhostlbl').textContent=on?'Shared':'Private';
  const setInp=$('#set-modelhost'),setWrap=$('#sethostwrap'),setHint=$('#set-modelhost-hint');
  if(setInp){setInp.checked=on;}
  if(setWrap){setWrap.classList.toggle('on',on);}
  if(setHint){
    setHint.textContent=on
      ?('Other devices can connect at '+ip)
      :'Only this computer can connect';
  }
  const stDef=$('#st-access-def');
  if(stDef)stDef.textContent=on?'default (your network)':'default (this computer)';
  const note=$('#srvhostnote');
  if(note){
    const runningHost=ACTIVE&&ACTIVE.host?ACTIVE.host:null;
    const mismatch=!!(ACTIVE&&ACTIVE.port!==((AV&&AV.port)||8086)&&runningHost&&runningHost!==host);
    if(mismatch){
      note.innerHTML='<span class="tag warn">running on '+esc(runningHost)+' · restart to change to '+esc(host)+'</span> '
        +'<button type="button" class="btn xs primary" id="srvhostrestart">Restart now</button>';
    }else if(on){
      const port=(ACTIVE&&ACTIVE.port)||'port';
      note.textContent=ip&&ip!=='127.0.0.1'
        ?('Other devices can connect at http://'+ip+':'+port+'/v1')
        :'Other devices on your network can connect';
    }else{
      note.textContent='Only this computer can connect';
    }
  }
  if(typeof stPreview==='function'&&$('#st-cmd'))stPreview();
}
async function loadModelHost(){
  try{
    MODEL_HOST_STATE=await api('/api/server/host');
    drawModelHost();
  }catch(e){}
}
async function restartMismatchedServers(){
  const btn=$('#srvhostrestart');
  if(btn){btn.disabled=true;btn.textContent='Restarting…';}
  try{
    const r=await post('/api/server/host',{host:MODEL_HOST_STATE.host,restart:true});
    MODEL_HOST_STATE=r;
    const errs=r.restart_errors||{};
    const errKeys=Object.keys(errs);
    if(r.restarted&&r.restarted.length){
      toast('Restarted '+r.restarted.join(' & ')+' on '+r.host,'ok',4500);
    }
    if(errKeys.length){
      toast('Restart error ('+errKeys.map(k=>k+': '+errs[k]).join('; ')+')','err',9000);
    }
    drawModelHost();
    await Promise.all([pollStatus(true),loadAvalonAccess(),loadAvalon()]);
  }catch(e){
    toast('Restart failed: '+e.message,'err',8000);
    if(btn){btn.disabled=false;btn.textContent='Restart now';}
  }
}
async function toggleModelHost(on){
  const inputs=['#hdrhost','#srvhost','#stratahost'].map(id=>$(id)).filter(Boolean);
  inputs.forEach(i=>i.disabled=true);
  try{
    const r=await post('/api/server/host',{lan:!!on,restart:false});
    MODEL_HOST_STATE=r;
    drawModelHost();
    await Promise.all([loadAvalonAccess(),loadAvalon(),pollStatus(true)]);
    if($('#launchdlg')&&$('#launchdlg').open)updateLaunchPreview();
    const need=r.needs_restart||[];
    if(need.length){
      const ok=await confirmDlg(
        'Apply bind host to running server?',
        'Saved: model servers will bind <b>'+esc(r.host)+'</b>'
          +(r.lan&&r.ip&&r.ip!=='127.0.0.1'?' (LAN: <code>'+esc(r.ip)+'</code>)':'')
          +'.<br><br>Restart running <b>'+esc(need.join(' & '))+'</b> now to apply immediately? (Cancel to apply on next launch.)',
        'Restart now',false);
      if(ok){await restartMismatchedServers();}
      else{toast('Saved ('+r.host+'). Restart the running server to apply.','warn',5000);}
    }else if(r.running&&r.running.strata&&r.running.strata.running){
      toast('Model servers set to '+r.host+'. Relaunch Strata to apply.','ok',5000);
    }else{
      toast(r.lan
        ?('Model servers set to 0.0.0.0'+(r.ip&&r.ip!=='127.0.0.1'?' (LAN: '+r.ip+')':''))
        :'Model servers set to 127.0.0.1 (this machine only)','ok',3500);
    }
  }catch(e){
    toast('Failed to update host: '+e.message,'err',8000);
    drawModelHost();
  }
  inputs.forEach(i=>i.disabled=false);
}
for(const id of ['#hdrhost','#srvhost','#stratahost']){
  const el=$(id);
  if(el)el.addEventListener('change',e=>toggleModelHost(e.target.checked));
}
$('#srvhostnote').addEventListener('click',e=>{
  if(e.target.closest('#srvhostrestart'))restartMismatchedServers();
});

/* ============================== server status, telemetry & bench ============================== */
let lastRunModel=null,wasLoading=false,TELE=null;
function chatTarget(){
  if(window.RC_TARGET)return window.RC_TARGET;   // F4: a remote host picked in the Chat/Remote tab
  const ap=(AV&&AV.port)||8086;
  if(ACTIVE&&ACTIVE.ready&&ACTIVE.port!==ap)return{alias:ACTIVE.alias,port:ACTIVE.port,src:'panel'};
  if(AV&&AV.running&&AV.state==='ready')return{alias:AV.model||'qwen3.8-flash-next',port:ap,src:'avalon'};
  if(ACTIVE&&ACTIVE.ready&&ACTIVE.port===ap)return{alias:'qwen3.8-flash-next',port:ap,src:'avalon'};
  if(KH&&KH.running&&KH.state==='ready')return{alias:KH.model,port:KH.port,src:'keyhole'};
  if(STRATA&&STRATA.running&&STRATA.health==='ready'&&STRATA.port)return{alias:STRATA.model||'strata',port:STRATA.port,src:'strata'};
  if(MAYA&&MAYA.running&&MAYA.state==='ready'&&MAYA.port)return{alias:MAYA.alias||MAYA.model_name||'maya',port:MAYA.port,src:'maya'};
  return null;
}
let PANEL_FAILS=0;
function panelReachable(ok){
  if(ok){
    if(PANEL_FAILS>=2)document.body.classList.remove('stale');
    PANEL_FAILS=0;return;
  }
  PANEL_FAILS++;
  if(PANEL_FAILS>=2){
    document.body.classList.add('stale');
    $('#hdrstatus').className='pill err';
    $('#hdrtext').textContent='panel unreachable · retrying';
    document.title='⚠ Panel unreachable — Inference Console';
  }
}
function drawHeader(){
  if(PANEL_FAILS>=2)return;   // keep the unreachable state until a status poll succeeds
  const p=$('#hdrstatus'),t=$('#hdrtext');
  const ct=chatTarget();
  if(ct){
    p.className='pill ok';
    t.textContent=ct.alias+' · :'+ct.port+(ct.src==='panel'?'':['avalon','keyhole','strata','maya'].includes(ct.src)?' · '+ct.src:'');
    document.title='● '+ct.alias+' — Inference Console';
  }else if(ACTIVE){
    p.className='pill warn';
    t.textContent=ACTIVE.alias+' · loading…';
    document.title='◌ Loading '+ACTIVE.alias+' — Inference Console';
  }else if(AV&&AV.running){
    p.className='pill warn';
    t.textContent='avalon · '+avLoading();
    document.title='◌ Avalon '+(AV.state==='down'?'not answering':'loading')+' — Inference Console';
  }else if(KH&&KH.running){
    p.className='pill warn';
    t.textContent='keyhole · '+(KH.state==='down'?'not answering':'loading…');
    document.title='◌ Keyhole '+(KH.state==='down'?'not answering':'loading')+' — Inference Console';
  }else if(STRATA&&STRATA.running){
    p.className='pill warn';
    t.textContent='strata · loading…';
    document.title='◌ Loading Strata — Inference Console';
  }else if(MAYA&&MAYA.running){
    p.className='pill warn';
    t.textContent=(MAYA.model_name||'maya')+' · loading…';
    document.title='◌ Loading Maya — Inference Console';
  }else{
    p.className='pill';
    t.textContent='No model running';
    document.title='Inference Console — Local Inference Manager';
  }
  noteEngineStates();
  const setDot=(id,st)=>{const d=$(id);if(d)d.className='ndot'+(st==='ok'?' ok':st==='warn'?' warn':'');};
  const ap=(AV&&AV.port)||8086;
  setDot('#nd-server',(ACTIVE&&ACTIVE.port!==ap)?(ACTIVE.ready?'ok':'warn'):'');
  setDot('#nd-avalon',(AV&&AV.running)?(AV.state==='ready'?'ok':'warn'):(ACTIVE&&ACTIVE.port===ap?(ACTIVE.ready?'ok':'warn'):''));
  setDot('#nd-keyhole',(KH&&KH.running)?(KH.state==='ready'?'ok':'warn'):'');
  setDot('#nd-strata',(STRATA&&STRATA.running)?(STRATA.health==='ready'?'ok':'warn'):'');
  setDot('#nd-maya',(MAYA&&MAYA.running)?(MAYA.state==='ready'?'ok':'warn'):'');
  enDot();if(tab==='engines')enDraw(false);
  const idleChip=$('#hdridle'),srvIdle=$('#srvidlechip');
  if(ACTIVE&&ACTIVE.ready&&ACTIVE.idle_unload_min>0&&ACTIVE.idle_remaining_s!=null){
    const txt='idle unload '+fmtUp(ACTIVE.idle_remaining_s);
    idleChip.textContent=txt;idleChip.classList.remove('hide');
    srvIdle.textContent=txt;srvIdle.classList.remove('hide');
  }else{
    idleChip.classList.add('hide');srvIdle.classList.add('hide');
  }
}
// Strata, Avalon, Keyhole and Maya refresh on their own tab; elsewhere this keeps the header, the chat
// target and the engines table true, so a load can be left alone and announces itself.
async function pollEngines(force){
  const get=(t,u,set)=>force||tab!==t?api(u).then(set).catch(()=>{}):null;
  await Promise.all([get('strata','/api/strata/status',s=>{STRATA=s}),get('avalon','/api/avalon/status',s=>{AV=s}),get('keyhole','/api/keyhole/status',s=>{KH=s}),get('maya','/api/maya/status',s=>{MAYA=s})]);
  drawHeader();drawChatTarget();
  const run=(MAYA&&MAYA.running&&MAYA.config_path?MAYA.config_path+'|'+MAYA.state:'')   // library rows show what loads or runs
    +(STRATA&&STRATA.running&&STRATA.form?JSON.stringify(STRATA.form)+STRATA.health:'')
    +(AV&&AV.running&&AV.model_path?AV.model_path+AV.state:'')+(KH&&KH.running?KH.model_path+KH.state:'');
  if(run!==ENG_ROW){ENG_ROW=run;renderModels()}
}
let ENG_ROW='';
const engLoading=()=>!!(AV&&AV.running&&AV.state!=='ready'||KH&&KH.running&&KH.state!=='ready'||STRATA&&STRATA.running&&STRATA.health!=='ready'||MAYA&&MAYA.running&&MAYA.state!=='ready');
const ENG_PREV={};
function noteEngineStates(){
  for(const [t,s,ready,name] of [['strata',STRATA,STRATA&&STRATA.health==='ready',STRATA&&STRATA.model],
    ['avalon',AV,AV&&AV.state==='ready',AV&&String(AV.model||'').split('/').pop()],
    ['keyhole',KH,KH&&KH.state==='ready',KH&&KH.model],['maya',MAYA,MAYA&&MAYA.state==='ready',MAYA&&(MAYA.alias||MAYA.model_name)]]){
    if(!s)continue;
    const now=s.running?(ready||s.state==='down'?'ready':'loading'):'stopped',was=ENG_PREV[t];ENG_PREV[t]=now;
    if((t==='avalon'||t==='keyhole')&&was==='ready'&&now==='stopped'&&s.last_exit&&Date.now()-USER_STOP_AT>20000)   // only a crash leaves last_exit
      toast(ENG_NAME[t]+' crashed: '+exitHeadline(s.last_exit).slice(0,220),'err',0,{sticky:true,actions:[{label:'Open log',run:()=>setTab(t)}]});
    if(was!=='loading'||now==='loading')continue;
    if(now==='ready'){playReadyChime();toast(ENG_NAME[t]+' ready'+(name?': '+name:'')+(s.port?' on :'+s.port:''),'ok',4500)}
    else if(Date.now()-USER_STOP_AT>20000){   // a stop we asked for is not a crash
      const le=s.last_exit||{},why=le.error||exitHeadline(le);
      if(t==='avalon')AV_TGT_SIG='';   // the server may have reselected the previous pack
      toast(ENG_NAME[t]+' stopped while loading'+(why?': '+String(why).slice(0,220):'')+(le.reselected?'. Selected '+le.reselected+' again.':''),'err',0,{sticky:true,actions:[{label:'Open log',run:()=>setTab(t)}]});
    }
  }
}
let PREV_SRV=null,LAST_EXIT_TS=null,LAST_EXIT_SEEDED=false,USER_STOP_AT=0;
function exitHeadline(le){
  const tail=(le.tail||[]).map(String).filter(l=>l.trim());
  return tail.find(l=>/error|fail|abort|out of memory|oom|invalid|cannot|unable/i.test(l))||tail[0]||'';
}
function noteLastExit(st,prevSrv){
  const le=st.last_exit;
  const ts=le&&typeof le==='object'?le.ts:null;
  if(!LAST_EXIT_SEEDED){LAST_EXIT_SEEDED=true;LAST_EXIT_TS=ts;return;}  // old exits are not news
  if(ts==null||ts===LAST_EXIT_TS)return;
  LAST_EXIT_TS=ts;
  if(st.running||!(prevSrv==='loading'||prevSrv==='ready'))return;
  // A stop we asked for is not a crash: clean exit, SIGTERM from the panel, or a recent Stop click.
  if(le.rc===0||le.rc===-15||le.rc===143||Date.now()-USER_STOP_AT<20000)return;
  const name=String(le.model||'').split('/').pop();
  const line=exitHeadline(le);
  toast('llama-server '+(prevSrv==='loading'?'crashed while loading':'exited')+' (rc '+le.rc+')'
    +(name?' · '+name:'')+(line?': '+line.slice(0,220):''),'err',0,
    {sticky:true,actions:[{label:'Open log',run:()=>setTab('server')}].concat(typeof lgCrashActions==='function'?lgCrashActions(le.model):[])});
}
function lastExitHtml(le){
  if(!le||typeof le!=='object'||le.ts==null)return '';
  const tail=(le.tail||[]).map(String);
  return '<details style="margin-top:8px;width:100%"><summary class="hint">Last exit · rc '+esc(le.rc)
    +(le.model?' · '+esc(String(le.model).split('/').pop()):'')+' · '+esc(ago(le.ts))+'</summary>'
    +(tail.length?'<pre class="log" style="max-height:200px">'+tail.map(esc).join('\n')+'</pre>':'')+'</details>';
}
function pollStatus(force){
  return api('/api/server/status').then(st=>{
    panelReachable(true);
    const prevSrv=PREV_SRV;
    PREV_SRV=st.running?(st.ready?'ready':'loading'):'stopped';
    noteLastExit(st,prevSrv);
    const nowLoading=!!(st.running&&!st.ready);
    if(wasLoading&&st.running&&st.ready){
      playReadyChime();
      toast('Model ready: '+st.alias+' on :'+st.port,'ok',4500);
    }
    wasLoading=nowLoading;
    ACTIVE=st.running?st:null;
    const chip=$('#srvchip');
    chip.textContent=st.running?(st.ready?'running · ready':'running · loading'):'stopped';
    chip.className='tag '+(st.running?(st.ready?'ok':'warn'):'mut');
    if(st.configured_host&&st.configured_host!==MODEL_HOST_STATE.host){
      MODEL_HOST_STATE.host=st.configured_host;
      MODEL_HOST_STATE.lan=st.configured_host==='0.0.0.0';
    }
    if(st.running){
      const bindHost=st.host||'127.0.0.1';
      const lanUrl=(bindHost==='0.0.0.0'&&MODEL_HOST_STATE.ip&&MODEL_HOST_STATE.ip!=='127.0.0.1')
        ?('http://'+MODEL_HOST_STATE.ip+':'+st.port+'/v1'):'';
      $('#srvdetail').innerHTML=[
        ['alias',st.alias],['pid',st.pid],['host',bindHost],['port',':'+st.port],['preset',st.preset],
        ['uptime',fmtUp(st.uptime)],st.adopted?['source','adopted']:null]
        .filter(Boolean).map(kv=>'<span class="tag'+(kv[0]==='host'&&kv[1]==='0.0.0.0'?' ok':'')+'">'+esc(kv[0])+' <b>'+esc(kv[1])+'</b></span>').join('')
        +'<button class="btn xs" data-copy="http://127.0.0.1:'+st.port+'/v1">Copy base URL</button>'+proxyCopyBtn()
        +(lanUrl?'<span class="tag ok">LAN · '+esc(lanUrl)+'</span><button class="btn xs" data-copy="'+esc(lanUrl)+'">Copy LAN URL</button>':'');
      if(st.cmd){$('#srvcmdwrap').classList.remove('hide');$('#srvcmd').textContent=st.cmd;}
      else $('#srvcmdwrap').classList.add('hide');
      $('#srvstop').disabled=false;$('#agentsbtn').disabled=false;
    }else{
      $('#srvdetail').innerHTML='<button class="btn primary" data-goto="models">Pick a model to launch…</button> <span class="hint">or press ⌘K anywhere</span>'
        +lastExitHtml(st.last_exit);
      $('#srvcmdwrap').classList.add('hide');
      $('#srvstop').disabled=true;$('#agentsbtn').disabled=true;
    }
    drawModelHost();
    const now=ACTIVE?ACTIVE.model:null;
    if(force||now!==lastRunModel){lastRunModel=now;renderModels()}
    drawHeader();drawChatTarget();
  },()=>panelReachable(false)).catch(()=>{});
}
$('#srvdetail').addEventListener('click',e=>{const b=e.target.closest('[data-copy]');if(b)return copy(b.dataset.copy,'Base URL');
  const g=e.target.closest('[data-goto]');if(g)setTab(g.dataset.goto)});
$('#srvcopycmd').addEventListener('click',()=>copy($('#srvcmd').textContent,'Launch command'));
const DEDUCE_LABELS={preset:'Preset',ctx:'Context',ngl:'GPU layers',threads:'Threads',tbatch:'Batch threads',fa:'Flash attention',
  ctk:'KV cache K',ctv:'KV cache V',parallel:'Parallel slots',batch:'Batch',ubatch:'Micro-batch',ncmoe:'CPU MoE layers',keep:'Keep',
  mlock:'mlock',no_mmap:'No mmap',ot:'Tensor overrides',tensor_split:'Tensor split',jinja:'Jinja',draft:'Draft model',
  draft_max:'Draft max',draft_min:'Draft min',extra_args:'Extra args'};
async function showDeduced(){
  let d;try{d=await api('/api/server/deduce')}catch(e){return toast('Could not read the launch config: '+e.message,'err')}
  const p=d.profile,src=d.sources||{},fmt=v=>v===true?'yes':v===false?'no':(v===''||v==null)?'—':String(v);
  const rows=Object.keys(DEDUCE_LABELS).filter(k=>k in p&&k!=='extra_args'&&(src[k]||!['mlock','no_mmap','ot','tensor_split','draft','draft_max','draft_min','keep','tbatch','ncmoe'].includes(k)))
    .map(k=>'<tr><td>'+esc(DEDUCE_LABELS[k])+'</td><td><b>'+esc(fmt(p[k]))+'</b></td><td class="hint">'+esc(src[k]||'llama.cpp default')+'</td></tr>')
    .concat(Object.entries(p.knobs||{}).map(([k,v])=>'<tr><td>'+esc(k.replace(/_/g,' '))+'</td><td><b>'+esc(fmt(v))+'</b></td><td class="hint">'+esc(src['knobs.'+k]||'')+'</td></tr>')).join('');
  const diff=(d.diff||[]).filter(x=>x.key!=='updated_at');
  const html='<div class="hint" style="margin-bottom:6px">'+esc((d.model||'').split('/').pop())
      +(d.unit?' · systemd <code>'+esc(d.unit)+'</code>':'')+(d.own_binary?'':' · other llama.cpp build: <code>'+esc(d.binary)+'</code>')+'</div>'
    +'<div style="max-height:46vh;overflow:auto"><table class="kvtable" style="width:100%;font-size:.85rem"><tbody>'+rows+'</tbody></table>'
    +(d.extra&&d.extra.length?'<div style="margin-top:8px"><b>Extra args</b> <span class="hint">(no form field; passed through unchanged)</span><pre class="log" style="white-space:pre-wrap;max-height:120px">'+esc(d.extra.join('\n'))+'</pre></div>':'')
    +(d.dropped&&d.dropped.length?'<div class="hint">Set by the panel on each launch, not saved: '+esc(d.dropped.join(', '))+'</div>':'')
    +((d.notes||[]).length?'<ul class="hint" style="margin:6px 0 0 1.1rem">'+d.notes.map(n=>'<li>'+esc(n)+'</li>').join('')+'</ul>':'')
    +(d.saved?(diff.length?'<div style="margin-top:8px"><b>Differs from the saved profile:</b><ul class="hint" style="margin:4px 0 0 1.1rem">'
        +diff.map(x=>'<li>'+esc(DEDUCE_LABELS[x.key]||x.key)+': saved <b>'+esc(fmt(typeof x.saved==='object'?JSON.stringify(x.saved):x.saved))+'</b>, running <b>'+esc(fmt(typeof x.running==='object'?JSON.stringify(x.running):x.running))+'</b></li>').join('')+'</ul></div>'
        :'<div class="hint" style="margin-top:8px">✓ Matches the saved launch profile.</div>'):'')
    +(d.own_binary?'':'<div class="hint" style="margin-top:6px">A panel launch uses the panel\'s llama-server build, so flags only the other build knows may need adjusting.</div>')
    +'</div>';
  const save=await confirmDlg('Launch config of the running server',html,d.saved?(diff.length?'Replace saved profile':'Save again'):'Save as launch profile');
  if(!save)return;
  try{await post('/api/server/deduce/save');toast('Saved as '+(d.model||'').split('/').pop()+'\'s launch profile','ok');if(typeof loadModels==='function')loadModels()}
  catch(e){toast('Save failed: '+e.message,'err')}
}
$('#srvdeduce').addEventListener('click',showDeduced);
$('#srvstop').addEventListener('click',async()=>{
  if(!await confirmDlg('Stop server','Stop the loaded model? Running requests will be interrupted.','Stop',true))return;
  $('#srvstop').disabled=true;USER_STOP_AT=Date.now();
  try{await post('/api/server/stop');toast('Server stopped','ok')}catch(e){toast('Stop failed: '+e.message,'err')}
  pollStatus(true);$('#srvstop').disabled=false;
});

async function pollTelemetry(){
  try{
    const t=await api('/api/server/telemetry');TELE=t;
    const hdrTps=$('#hdrtps'),hdrKv=$('#hdrkv');
    if(t.running){
      if(t.gen_tps){hdrTps.textContent=t.gen_tps+' tok/s';hdrTps.classList.remove('hide');}
      else hdrTps.classList.add('hide');
      if(t.kv_max){hdrKv.textContent='KV '+t.kv_pct+'%';hdrKv.classList.remove('hide');}
      else hdrKv.classList.add('hide');
    }else{
      hdrTps.classList.add('hide');hdrKv.classList.add('hide');
    }
    $('#t-gen-tps').textContent=t.gen_tps!=null?t.gen_tps:'—';
    $('#t-gen-src').textContent=t.slots_busy>0?'generating':(t.running?'ready':'offline');
    $('#t-gen-src').className='tag '+(t.slots_busy>0?'ok':(t.running?'acc':'mut'));
    $('#t-gen-sub').textContent=t.tokens_predicted_total?n0(t.tokens_predicted_total)+' total generated tokens':'Waiting for requests';
    $('#t-pp-tps').textContent=t.prompt_tps!=null?t.prompt_tps:'—';
    $('#t-kv-pct').textContent=(t.kv_pct||0)+'%';
    $('#t-kv-used').textContent=n0(t.kv_used||0);
    $('#t-kv-max').textContent=n0(t.kv_max||0);
    const kvm=$('#t-kv-meter');
    kvm.className='meter '+lvlCls(t.kv_pct||0);
    kvm.innerHTML='<i style="width:'+Math.min(100,t.kv_pct||0)+'%"></i>';
    $('#t-slot-badge').textContent=(t.slots_busy||0)+' / '+(t.slots_total||0);
    $('#t-slot-busy').textContent=t.slots_busy||0;
    $('#t-slot-pills').innerHTML=(t.slots||[]).map(s=>
      '<span class="tag '+(s.busy?'ok':'mut')+'">#'+s.id+' '+(s.busy?'busy':'idle')+(s.n_past?' ('+n0(s.n_past)+' tok)':'')+'</span>'
    ).join('')||'<span class="hint">no active slots</span>';
  }catch(e){}
}

async function loadBenchmarks(){
  try{
    const list=await api('/api/benchmarks');
    if(!list.length){
      $('#benchtable').innerHTML='<div class="empty"><b>No benchmark runs recorded yet</b>Start any model (or Avalon) and click <strong>Run benchmark</strong> above to measure prompt eval tok/s, generation tok/s, time to first token, and VRAM usage.</div>';
      return;
    }
    const maxTps=Math.max(1,...list.map(b=>b.gen_tps||0));
    $('#benchtable').innerHTML='<div class="tbl-wrap"><table class="tbl"><thead><tr>'
      +'<th>Model</th><th>Preset</th><th>Gen speed</th><th>Prompt eval</th><th>TTFT</th><th>Tokens</th><th>VRAM</th><th>When</th>'
      +'</tr></thead><tbody>'+list.map(b=>{
        const w=Math.max(4,Math.round(100*(b.gen_tps||0)/maxTps));
        return '<tr>'
          +'<td><b>'+esc(b.model)+'</b></td>'
          +'<td><span class="tag mut">'+esc(b.preset||'—')+'</span></td>'
          +'<td style="min-width:150px"><div style="display:flex;align-items:center;gap:8px"><b style="color:var(--ok)">'+b.gen_tps+' tok/s</b>'
          +'<div class="meter" style="flex:1;margin:0;height:6px"><i style="width:'+w+'%"></i></div></div></td>'
          +'<td>'+(b.prompt_tps!=null?b.prompt_tps+' tok/s':'—')+'</td>'
          +'<td>'+n0(b.ttft_ms)+' ms</td>'
          +'<td>'+n0(b.completion_tokens)+' tok ('+b.total_s+'s)</td>'
          +'<td>'+(b.vram_mb?n0(b.vram_mb)+' MB':'—')+'</td>'
          +'<td class="hint">'+esc(ago(b.ts))+'</td></tr>';
      }).join('')+'</tbody></table></div>';
  }catch(e){}
}
$('#benchrun').addEventListener('click',async()=>{
  const b=$('#benchrun');b.disabled=true;const old=b.textContent;b.textContent='Benchmarking…';
  const t0=Date.now();
  const tm=setInterval(()=>{b.textContent='Benchmarking… '+Math.round((Date.now()-t0)/1000)+'s'},1000);
  try{
    const r=await post('/api/benchmarks/run',{prompt_key:$('#benchprompt').value,max_tokens:Number($('#benchmax').value)||160});
    toast('Benchmark complete: '+r.gen_tps+' tok/s (TTFT '+r.ttft_ms+' ms)','ok',5000);
    await loadBenchmarks();await loadModels();
  }catch(e){toast('Benchmark failed: '+e.message,'err',9000)}
  clearInterval(tm);b.disabled=false;b.textContent=old;
});
$('#benchclear').addEventListener('click',async()=>{
  if(!await confirmDlg('Clear benchmarks','Remove all saved benchmark results?','Clear',true))return;
  try{await api('/api/benchmarks',{method:'DELETE'});loadBenchmarks();loadModels();toast('Benchmark history cleared','ok')}
  catch(e){toast('Failed: '+e.message,'err')}
});

/* ============================== private coding eval ============================== */
let EVALPOLL=null;
let EVAL_PROG=null,TUNE_ST=null,EVAL_CANCEL_OK=true,EVAL_STARTING=false;
function paintEvalStatus(p){
  if(!p)return;
  EVAL_PROG=p;
  // The run button stays disabled (with elapsed time) for as long as the server says a run is live.
  const b=$('#evalrun'),c=$('#evalcancel');
  if(p.running){
    const el=p.started?fmtUp(Math.max(0,Date.now()/1000-p.started)):'';
    b.disabled=true;b.textContent='Running…'+(el?' '+el:'');
    c.classList.toggle('hide',!EVAL_CANCEL_OK);
  }else if(!EVAL_STARTING){
    b.disabled=false;b.textContent='Run task';c.classList.add('hide');c.disabled=false;
  }
  const lines=(p.lines||[]).slice(-4);
  const head=p.running?('running <b>'+esc(p.task)+'</b> — '+esc(p.stage||'')+(p.turn?' (turn '+p.turn+')':'')):'idle';
  $('#evalstatus').innerHTML=head+(lines.length?'<br><span style="opacity:.75">'+lines.map(esc).join('<br>')+'</span>':'');
}
function evalTable(list){
  if(!list.length){
    $('#evaltable').innerHTML='<div class="empty"><b>No eval runs recorded yet</b>Load a model, pick a task, and press <b>Run task</b>. Each run is graded by that task&rsquo;s own verifier command on this machine.</div>';
    return;
  }
  $('#evaltable').innerHTML='<div class="tbl-wrap"><table class="tbl"><thead><tr>'
    +'<th>Task</th><th>Model</th><th>Result</th><th>Turns</th><th>Time</th><th>When</th>'
    +'</tr></thead><tbody>'+list.map(r=>'<tr>'
      +'<td><b>'+esc(r.task)+'</b>'+(r.error?'<br><span class="hint">'+esc(r.error)+'</span>':'')+'</td>'
      +'<td>'+esc(r.model||'—')+'</td>'
      +'<td>'+(r.passed?'<span class="tag ok">pass</span>':'<span class="tag err">fail</span>')+'</td>'
      +'<td>'+(r.turns||0)+'</td>'
      +'<td>'+(r.seconds||0)+'s</td>'
      +'<td class="hint">'+esc(ago(r.ts))+'</td></tr>').join('')+'</tbody></table></div>';
}
async function loadEval(){
  try{
    const d=await api('/api/eval/tasks');
    const sel=$('#evaltask');
    if(!(d.tasks||[]).length){
      sel.innerHTML='<option value="">no tasks manifest</option>';
      evalTable([]);
      $('#evaltable').innerHTML='<div class="empty"><b>No eval tasks found</b>Write a manifest to <code>'+esc(d.manifest||'')+'</code> or set <code>eval_tasks</code> in config.json. See eval_bench.py for the record shape.</div>';
      return;
    }
    const cur=sel.value;
    sel.innerHTML=d.tasks.map(t=>'<option value="'+esc(t.id)+'">'+esc(t.id)+(t.language?' · '+esc(t.language):'')+'</option>').join('');
    if(cur&&d.tasks.some(t=>t.id===cur))sel.value=cur;
    evalTable(d.results||[]);
    paintEvalStatus(d.progress);
    if(d.progress&&d.progress.running)startEvalPoll();
  }catch(e){}
}
function startEvalPoll(){
  if(EVALPOLL)return;
  EVALPOLL=setInterval(async()=>{
    if(document.hidden||INFLIGHT.evalpoll)return;
    INFLIGHT.evalpoll=true;
    try{
      const p=await api('/api/eval/status');
      paintEvalStatus(p);
      if(!p.running){clearInterval(EVALPOLL);EVALPOLL=null;await loadEval();
        const d=await api('/api/eval/results');
        const last=(d||[])[0];
        if(last)toast(last.passed?'Eval passed: '+last.task:'Eval failed: '+last.task,last.passed?'ok':'err',6000);
      }
    }catch(e){clearInterval(EVALPOLL);EVALPOLL=null}
    finally{INFLIGHT.evalpoll=false}
  },1500);
}
$('#evalrun').addEventListener('click',async()=>{
  const b=$('#evalrun');const id=$('#evaltask').value;
  if(!id){toast('No eval task selected','err');return}
  b.disabled=true;b.textContent='Starting…';EVAL_STARTING=true;
  try{
    await post('/api/eval/run',{task_id:id});
    toast('Eval started: '+id,'ok',4000);
    paintEvalStatus({running:true,task:id,started:Date.now()/1000,lines:[]});
    startEvalPoll();
  }catch(e){toast('Eval failed to start: '+e.message,'err',9000);b.disabled=false;b.textContent='Run task'}
  EVAL_STARTING=false;
});
$('#evalcancel').addEventListener('click',async()=>{
  const c=$('#evalcancel');
  if(!await confirmDlg('Cancel eval','Stop the running eval task? Its result is not recorded.','Cancel eval',true))return;
  c.disabled=true;
  try{
    const r=await fetch('/api/eval/cancel',{method:'POST',headers:{'Content-Type':'application/json','X-IC':'1'},body:'{}'});
    if(r.status===401)return authRedirect();
    if(r.status===404||r.status===405){EVAL_CANCEL_OK=false;c.classList.add('hide');
      return toast('This panel version cannot cancel an eval; it stops after its current turn','warn',6000);}
    if(!r.ok)throw new Error(await errText(r));
    toast('Cancelling eval…','ok');
  }catch(e){toast('Cancel failed: '+e.message,'err');c.disabled=false}
});
$('#evalclear').addEventListener('click',async()=>{
  if(!await confirmDlg('Clear eval results','Remove all saved eval results?','Clear',true))return;
  try{await api('/api/eval/results',{method:'DELETE'});loadEval();toast('Eval history cleared','ok')}
  catch(e){toast('Failed: '+e.message,'err')}
});

/* ============================== log viewer ============================== */
// Follow only while the reader is already at the bottom; scrolling up to read pauses it.
function nearBottom(el){return el.scrollHeight-el.scrollTop-el.clientHeight<48}
let LOGTEXT='';
function paintLog(){
  const f=$('#logfilter').value.trim().toLowerCase();
  const lines=LOGTEXT?LOGTEXT.split('\n'):[];
  const shown=lines.filter(l=>!f||l.toLowerCase().includes(f));
  const html=shown.map(l=>{
    const e=esc(l);
    if(/error|failed|exception|abort|refused/i.test(l))return '<span class="e">'+e+'</span>';
    if(/warn|deprecat/i.test(l))return '<span class="w">'+e+'</span>';
    if(/^\s*$/.test(l))return '<span class="g">·</span>';
    return e;
  }).join('\n');
  const p=$('#log');
  if(p.innerHTML!==html){const nb=nearBottom(p);p.innerHTML=html;if($('#logauto').checked&&nb)p.scrollTop=1e9}
  $('#logn').textContent=lines.length?shown.length+' / '+lines.length+' lines':'';
}
async function refreshLog(){
  try{const d=await api('/api/server/log');
    if(d.log!==LOGTEXT){LOGTEXT=d.log;paintLog()}}catch(e){}
}
$('#logfilter').addEventListener('input',paintLog);
$('#logauto').addEventListener('change',()=>{if($('#logauto').checked){const p=$('#log');p.scrollTop=1e9}});
$('#logwrap').addEventListener('change',e=>$('#log').classList.toggle('wrapoff',!e.target.checked));
$('#logcopy').addEventListener('click',()=>copy(LOGTEXT,'Log'));
$('#logsave').addEventListener('click',()=>{
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([LOGTEXT],{type:'text/plain'}));
  a.download='inference-console-'+new Date().toISOString().slice(0,16).replace(/[:T]/g,'-')+'.log';
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),4000)});

/* ============================== vitals ============================== */
const VH={gpu:[],cpu:[],mem:[]};let VIT=null,VT=0;
function pushHist(){
  if(!VIT)return;
  const add=(k,v)=>{if(v==null)return;const a=VH[k];a.push(v);if(a.length>70)a.shift()};
  add('gpu',VIT.gpu?Math.round(100*(VIT.gpu.used_mb||0)/(VIT.gpu.total_mb||1)):null);
  add('cpu',VIT.cpu?VIT.cpu.percent:null);
  add('mem',VIT.mem?Math.round(100*VIT.mem.used_gb/VIT.mem.total_gb):null);
}
function spark(arr){
  if(!arr||arr.length<3)return '<div style="height:26px"></div>';
  const w=100,ht=26,mx=Math.max.apply(null,arr.concat([1]));
  const pts=arr.map((v,i)=>((i/(arr.length-1))*w).toFixed(1)+','+(ht-1.5-(v/mx)*(ht-4)).toFixed(1)).join(' ');
  return '<svg class="spark" viewBox="0 0 '+w+' '+ht+'" preserveAspectRatio="none" aria-hidden="true">'
    +'<polyline points="'+pts+'" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round"/></svg>';
}
const lvlCls=p=>p>=90?'err':p>=75?'warn':'';
function card(o){
  const mCls=lvlCls(o.pct||0)||(o.meter||'');
  return '<div class="card" style="margin:0;color:var(--'+(o.tone||'acc')+');'+(o.raw||'')+'">'
    +'<div class="hd" style="margin-bottom:8px"><h2 style="color:var(--on-surface-variant);font-size:13px">'+o.title+'</h2>'
    +'<span class="tag" style="color:inherit">'+o.badge+'</span></div>'
    +'<div class="stat" style="color:var(--on-surface)">'+o.big+'</div>'
    +'<div class="meter '+mCls+'"><i style="width:'+Math.min(100,o.pct||0)+'%"></i></div>'+spark(o.hist)+'</div>';
}
function drawVitals(){
  if(!VIT){$('#vitals').innerHTML='<div class="empty"><b>No vitals yet</b>Sensors unreadable on this host.</div>';return}
  const v=VIT;let out='';
  const live=v.gpu&&v.gpu.source!=='llama-devices';
  if(v.gpu&&!live)out+='<div class="card" style="margin:0"><div class="hd" style="margin-bottom:8px"><h2 style="color:var(--on-surface-variant);font-size:13px">Graphics</h2></div><div class="stat">'
    +esc(v.gpu.name)+'</div><p class="hint" style="margin:8px 0 0">Models can use up to '+gbs(v.gpu.total_mb)+(v.gpu.unified?', shared with the rest of the system':'')+'. It has no sensors the panel can read.</p></div>';
  if(live){
    const g=v.gpu,pct=Math.round(100*(g.used_mb||0)/(g.total_mb||1)),idle=g.util===0;
    const bits=[g.power_w!=null?g.power_w+' W':null,idle?null:(g.fan_rpm?g.fan_rpm+' RPM':null),
      idle?null:(g.sclk_mhz?g.sclk_mhz+' MHz':null),g.mclk_mhz?g.mclk_mhz+' MHz mem':null].filter(Boolean);
    out+=card({title:'Graphics memory'+(g.stale?' · cached':''),tone:idle?'mut':'primary',pct:pct,
      badge:(idle?'idle':(g.temp!=null?g.temp+'°C jct':'')+(g.temp_mem!=null?' · '+g.temp_mem+'°C mem':''))+(g.stale?' · stale':'')+' · '+(g.util||0)+'% util',
      big:n0(g.used_mb)+' <small>/ '+n0(g.total_mb)+' MB</small>',hist:VH.gpu});
    if(bits.length)out+='<div class="card" style="margin:0"><div class="hd" style="margin-bottom:8px"><h2 style="color:var(--on-surface-variant);font-size:13px">GPU clocks &amp; power</h2></div>'
      +'<div class="kvs">'+bits.map(b=>'<span class="tag">'+esc(b)+'</span>').join('')+'</div>'
      +'<p class="hint" style="margin:8px 0 0">Sensors sleep with the card; readings are held until it wakes.</p></div>';
  }
  if(v.mem){const p=Math.round(100*v.mem.used_gb/v.mem.total_gb);
    out+=card({title:'System RAM',tone:'secondary',meter:'sec',pct:p,badge:p+'%',big:v.mem.used_gb+' <small>/ '+v.mem.total_gb+' GB</small>',hist:VH.mem})}
  if(v.cpu){out+=card({title:'CPU Load',tone:'success',meter:'ok',pct:v.cpu.percent,badge:(v.cpu.cores||'?')+' threads',
      big:v.cpu.percent+'%',hist:VH.cpu})}
  Object.keys(v.disk||{}).forEach(k=>{const d=v.disk[k],p=Math.round(100*d.used_gb/d.total_gb);
    out+=card({title:'Disk '+k,tone:'primary',pct:p,badge:(d.free_gb!=null?d.free_gb+' GB free':p+'%'),big:d.used_gb+' <small>/ '+d.total_gb+' GB</small>'})});
  if(!out)out='<div class="empty"><b>No vitals yet</b>Sensors unreadable on this host.</div>';
  $('#vitals').innerHTML=out;
  $('#vupdatetime').textContent='updated '+Math.max(0,Math.round((Date.now()-VT)/1000))+'s ago';
  if(live&&v.gpu.total_mb){
    const gp=Math.round(100*(v.gpu.used_mb||0)/v.gpu.total_mb);
    $('#rv-mem-lbl').textContent='VRAM';
    $('#rv-mem-val').textContent=(v.gpu.used_mb/1024).toFixed(1)+'/'+(v.gpu.total_mb/1024).toFixed(0)+'G';
    $('#rv-mem-bar').className='meter '+lvlCls(gp);
    $('#rv-mem-bar').innerHTML='<i style="width:'+Math.min(100,gp)+'%"></i>';
  }else if(v.mem&&v.mem.total_gb){
    const mp=Math.round(100*v.mem.used_gb/v.mem.total_gb);
    $('#rv-mem-lbl').textContent='RAM';
    $('#rv-mem-val').textContent=v.mem.used_gb+'/'+v.mem.total_gb+'G';
    $('#rv-mem-bar').className='meter '+lvlCls(mp);
    $('#rv-mem-bar').innerHTML='<i style="width:'+Math.min(100,mp)+'%"></i>';
  }
  if(v.cpu)$('#rv-cpu-val').textContent=v.cpu.percent+'%';
}
async function refreshVitals(){
  try{VIT=await api('/api/vitals');VT=Date.now();pushHist();drawVitals()}catch(e){drawVitals()}
}
$('#vrefresh').addEventListener('click',refreshVitals);

/* ============================== chat ============================== */
let HIST=[],CHATS_CACHE=[],CID=null,BUSY=false,AC=null,PENDING_TRUNC=null,STREAM=null;
const DEF_SYS='You are a helpful local assistant. Be concise.';
$('#sysprompt').value=localStorage.getItem('ic.sys')||DEF_SYS;
function syncSamplingLabels(){
  $('#sp-temp-v').textContent=Number($('#sp-temp').value).toFixed(2);
  $('#sp-topp-v').textContent=Number($('#sp-topp').value).toFixed(2);
  $('#sp-minp-v').textContent=Number($('#sp-minp').value).toFixed(2);
  $('#sp-rep-v').textContent=Number($('#sp-rep').value).toFixed(2);
  const mx=Number($('#sp-max').value)||0;
  $('#sp-max-v').textContent=mx>0?n0(mx)+' tok':'default';
}
['sp-temp','sp-topp','sp-minp','sp-rep','sp-max'].forEach(id=>{
  const saved=localStorage.getItem('ic.'+id);
  if(saved!=null)$('#'+id).value=saved;
  $('#'+id).addEventListener('input',()=>{syncSamplingLabels();localStorage.setItem('ic.'+id,$('#'+id).value)});
});
syncSamplingLabels();
$('#sp-reset').addEventListener('click',()=>{
  $('#sysprompt').value=DEF_SYS;localStorage.setItem('ic.sys',DEF_SYS);
  const defs={'sp-temp':'0.7','sp-topp':'0.95','sp-minp':'0.05','sp-rep':'1.05','sp-max':'0'};
  Object.keys(defs).forEach(k=>{$('#'+k).value=defs[k];localStorage.removeItem('ic.'+k);});
  syncSamplingLabels();toast('Sampling defaults restored','ok',1800);
});
$('#sysbtn').addEventListener('click',()=>{
  const box=$('#sysbox');box.classList.toggle('hide');
  if(box.classList.contains('hide'))localStorage.setItem('ic.sys',$('#sysprompt').value||DEF_SYS);
  else $('#sysprompt').focus();
});
$('#sysprompt').addEventListener('change',()=>localStorage.setItem('ic.sys',$('#sysprompt').value||DEF_SYS));

function drawChatTarget(){
  const ct=chatTarget(),t=$('#chatmodel');
  if(ct){t.className='tag ok';t.textContent=ct.alias+' · :'+ct.port}
  else{t.className='tag warn';t.textContent='no model loaded'}
  $('#sendbtn').disabled=BUSY||!ct;
  $('#chatnote').textContent=ct?'':'Start a model on the Models page to chat.';
}
function md(src){
  const blocks=[];
  let s=String(src||'').replace(/```(\w*)\n?([\s\S]*?)```/g,(m,lang,code)=>{
    const clean=String(code).replace(/\n+$/,'');
    blocks.push('<div class="codewrap"><div class="codebar"><span>'+esc(lang||'code')+'</span>'
      +'<button type="button" class="btn xs" data-copy="'+esc(clean)+'">Copy code</button></div>'
      +'<pre><code>'+esc(clean)+'</code></pre></div>');
    return '\u0000'+(blocks.length-1)+'\u0000';
  });
  s=esc(s);
  s=s.replace(/`([^`\n]+)`/g,'<code>$1</code>');
  s=s.replace(/\*\*([^*\n]+)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/(^|[\s(])\*([^*\n]+)\*/g,'$1<em>$2</em>');
  s=s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  s=s.replace(/^#{1,4}\s+(.+)$/gm,'<div class="md-h">$1</div>');
  s=s.replace(/^(?:[-*]\s+.+(?:\n|$))+/gm,b=>'<ul>'+b.trim().split('\n')
    .map(l=>'<li>'+l.replace(/^[-*]\s+/,'')+'</li>').join('')+'</ul>');
  s=s.replace(/^(?:\d+[.)]\s+.+(?:\n|$))+/gm,b=>'<ol>'+b.trim().split('\n')
    .map(l=>'<li>'+l.replace(/^\d+[.)]\s+/,'')+'</li>').join('')+'</ol>');
  s=s.replace(/\n{2,}/g,'<br><br>').replace(/\n/g,'<br>');
  return s.replace(/\u0000(\d+)\u0000/g,(m,i)=>blocks[+i]);
}
function addMsg(m,idx){
  const d=document.createElement('div');
  d.className='msg '+(m.role==='user'?'u':'a');
  if(idx!=null)d.dataset.idx=idx;
  const body=md(m.content||'');
  const actions=m.role==='user'
    ?'<div class="bar"><button class="btn xs" data-edit="'+(idx!=null?idx:'')+'">Edit &amp; Resubmit</button><button class="btn xs" data-copy="'+esc(m.content)+'">Copy</button></div>'
    :(m.content?'<div class="bar"><button class="btn xs" data-regen="'+(idx!=null?idx:'')+'">Regenerate</button><button class="btn xs" data-copy="'+esc(m.content)+'">Copy</button></div>':'');
  d.innerHTML='<div class="who"><span>'+esc(m.role==='user'?'You':'Assistant')+'</span></div>'
    +(m.reasoning?'<details><summary>Reasoning trace</summary><div class="think">'+esc(m.reasoning)+'</div></details>':'')
    +'<div class="ans">'+(body||'<span class="typing">generating response…</span>')+'</div>'
    +actions;
  $('#chat').appendChild(d);
  $('#chat').scrollTop=1e9;
  return d;
}
function redrawThread(){
  $('#chat').innerHTML='';
  if(!HIST.length){emptyThread();return;}
  HIST.forEach((m,i)=>addMsg(m,i));
}
$('#chat').addEventListener('click',async e=>{
  const cp=e.target.closest('[data-copy]');
  if(cp)return copy(cp.dataset.copy,'Copied');
  const ed=e.target.closest('[data-edit]');
  if(ed&&!BUSY){
    const idx=Number(ed.dataset.edit);
    const msg=HIST[idx];if(!msg)return;
    $('#prompt').value=msg.content;autosize();saveDraft();$('#prompt').focus();
    // Only the local view is cut here; the saved chat is truncated when the edit is sent.
    HIST=HIST.slice(0,idx);
    PENDING_TRUNC=CID?{cid:CID,keep:idx}:null;
    redrawThread();
    $('#chatnote').textContent='Editing: sending replaces the rest of this chat. Reopen the chat to cancel.';
    return;
  }
  const rg=e.target.closest('[data-regen]');
  if(rg&&!BUSY){
    let idx=Number(rg.dataset.regen);
    if(isNaN(idx)||idx<0)idx=HIST.length-1;
    let userIdx=idx-1;
    while(userIdx>=0&&HIST[userIdx].role!=='user')userIdx--;
    if(userIdx<0)return;
    const promptText=HIST[userIdx].content;
    HIST=HIST.slice(0,userIdx);
    PENDING_TRUNC=CID?{cid:CID,keep:userIdx}:null;
    redrawThread();
    $('#prompt').value=promptText;
    send();
  }
});
function renderChatList(){
  const q=($('#csearch').value||'').trim().toLowerCase();
  const cs=CHATS_CACHE.filter(c=>!q||(c.title||'').toLowerCase().includes(q));
  const delSvg='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M18 6L6 18M6 6l12 12"/></svg>';
  const renSvg='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M12 20h9M16.5 3.5a2.12 2.12 0 013 3L7 19l-4 1 1-4z"/></svg>';
  $('#chatlist').innerHTML=cs.length?cs.map(c=>'<div class="citem'+(c.id===CID?' on':'')+'" data-id="'+c.id+'">'
    +'<span class="t" title="'+esc(c.title)+'">'+esc(c.title||'(untitled)')+'</span>'
    +'<span class="s">'+(c.msgs||0)+' · '+esc(ago(c.updated||c.created))+'</span>'
    +'<button class="btn xs" data-ren="'+c.id+'" data-title="'+esc(c.title||'')+'" title="Rename chat" aria-label="Rename chat">'+renSvg+'</button>'
    +'<button class="btn xs danger" data-del="'+c.id+'" title="Delete chat" aria-label="Delete chat">'+delSvg+'</button></div>').join('')
    :'<span class="hint">'+(CHATS_CACHE.length?'No matching chats.':'No chats yet — start one below.')+'</span>';
}
async function loadChatList(){
  try{CHATS_CACHE=await api('/api/chats');renderChatList();}catch(e){}
}
$('#csearch').addEventListener('input',renderChatList);
let REN_CID=null;
$('#ren-form').addEventListener('submit',async e=>{
  e.preventDefault();
  const next=$('#ren-input').value.trim();
  if(!next||!REN_CID)return;
  try{
    await post('/api/chats/'+REN_CID+'/rename',{title:next});
    if(CID===REN_CID)$('#chattitle').textContent=next;
    $('#renamedlg').close();loadChatList();toast('Conversation renamed','ok',2000);
  }catch(err){toast('Rename failed: '+err.message,'err')}
});
$('#chatlist').addEventListener('click',async e=>{
  const ren=e.target.closest('[data-ren]');
  if(ren){
    e.stopPropagation();
    REN_CID=ren.dataset.ren;
    $('#ren-input').value=ren.dataset.title||'';
    $('#renamedlg').showModal();
    $('#ren-input').focus();$('#ren-input').select();
    return;
  }
  const del=e.target.closest('[data-del]');
  if(del){
    e.stopPropagation();
    if(!await confirmDlg('Delete chat','This conversation will be removed from disk.','Delete',true))return;
    try{await api('/api/chats/'+del.dataset.del,{method:'DELETE'});
      if(CID===del.dataset.del)newChat();loadChatList()}catch(err){toast('Delete failed: '+err.message,'err')}
    return;
  }
  const it=e.target.closest('[data-id]');if(it)openChat(it.dataset.id);
});
async function openChat(id,quiet){
  try{
    const c=await api('/api/chats/'+id);CID=id;localStorage.setItem('ic.cid',id);PENDING_TRUNC=null;
    $('#chattitle').textContent=c.title||'Conversation';
    HIST=(c.messages||[]).filter(m=>m.role!=='system');
    redrawThread();loadChatList();return true;
  }catch(e){if(!quiet)toast('Could not open chat: '+e.message,'err');return false}
}
function emptyThread(){
  $('#chattitle').textContent='Conversation';
  $('#chat').innerHTML='<div class="empty"><b>New conversation</b>Pick a saved chat on the left, or type a message below.</div>';
}
function newChat(){CID=null;HIST=[];PENDING_TRUNC=null;localStorage.removeItem('ic.cid');emptyThread();loadChatList();$('#prompt').focus()}
$('#newchat').addEventListener('click',newChat);

$('#chatexportmd').addEventListener('click',()=>{
  if(!HIST.length)return toast('Nothing to export','warn');
  const mdOut=HIST.map(m=>'### '+(m.role==='user'?'User':'Assistant')+'\n\n'+(m.reasoning?'<think>\n'+m.reasoning+'\n</think>\n\n':'')+m.content).join('\n\n---\n\n');
  const url=URL.createObjectURL(new Blob([mdOut],{type:'text/markdown'}));
  const a=document.createElement('a');a.href=url;a.download='chat-'+(CID||'export')+'.md';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),4000);
});
$('#chatexportjson').addEventListener('click',()=>{
  if(!HIST.length)return toast('Nothing to export','warn');
  const url=URL.createObjectURL(new Blob([JSON.stringify(HIST,null,2)],{type:'application/json'}));
  const a=document.createElement('a');a.href=url;a.download='chat-'+(CID||'export')+'.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(url),4000);
});

const ta=$('#prompt');
// Unsent draft survives reloads; cleared when the message is sent.
function saveDraft(){try{if(ta.value)localStorage.setItem('ic.draft',ta.value);else localStorage.removeItem('ic.draft')}catch(_){}}
try{const dr=localStorage.getItem('ic.draft');if(dr&&!ta.value)ta.value=dr;}catch(_){}
ta.addEventListener('input',saveDraft);
// A reload or tab close mid-stream keeps what has arrived so far (keepalive outlives the page).
window.addEventListener('pagehide',()=>{
  saveDraft();
  const st=STREAM;
  if(!st||st.saved||!CID)return;
  const text=st.text();
  if(!text)return;
  st.saved=true;
  try{fetch('/api/chats/append',{method:'POST',keepalive:true,headers:{'Content-Type':'application/json','X-IC':'1'},
    body:JSON.stringify({id:CID,model:st.alias,role:'assistant',content:text.slice(-18000)+'\n\n(interrupted: page closed mid-reply)',
      reasoning:st.reasoning().slice(-2000)})})}catch(_){}
});
function autosize(){
  ta.style.height='auto';ta.style.height=Math.min(220,ta.scrollHeight)+'px';
  const len=ta.value.length;
  $('#chatcount').textContent=len?(n0(len)+' chars · ~'+n0(Math.ceil(len/4))+' tok'):'';
}
ta.addEventListener('input',autosize);
ta.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});
$('#sendbtn').addEventListener('click',send);
$('#stopbtn').addEventListener('click',()=>{if(AC)AC.abort()});

async function send(){
  const q=ta.value.trim();
  if(!q||BUSY)return;
  const ct=chatTarget();
  if(!ct)return toast('Start a model first on the Models page, or pick a remote host','warn');
  ta.value='';autosize();saveDraft();
  const th=$('#chat');if(th.querySelector('.empty'))th.innerHTML='';
  const um={role:'user',content:q};HIST.push(um);addMsg(um,HIST.length-1);
  BUSY=true;$('#sendbtn').disabled=true;$('#stopbtn').style.display='';
  if(PENDING_TRUNC){
    const pt=PENDING_TRUNC;PENDING_TRUNC=null;
    if(pt.cid===CID){try{await post('/api/chats/'+CID+'/truncate',{keep:pt.keep})}catch(err){}}
  }
  try{
    const r0=await post('/api/chats/append',{id:CID,model:ct.alias,role:'user',content:q});
    if(r0&&r0.id){CID=r0.id;localStorage.setItem('ic.cid',CID);loadChatList();}
  }catch(e){}
  const asstIdx=HIST.length;
  const box=addMsg({role:'assistant',content:''},asstIdx);
  const ans=box.querySelector('.ans'),who=box.querySelector('.who');
  AC=new AbortController();
  let buff='',bufa='',t0=0,toks=0,stopped=false,hadErr=false;
  const stream={alias:ct.alias,saved:false,text:()=>bufa||'',reasoning:()=>buff||''};STREAM=stream;
  const payload={
    messages:[{role:'system',content:$('#sysprompt').value||DEF_SYS}].concat(HIST.map(m=>({role:m.role,content:m.content}))),
    temperature:Number($('#sp-temp').value),
    top_p:Number($('#sp-topp').value),
    min_p:Number($('#sp-minp').value),
    repeat_penalty:Number($('#sp-rep').value)
  };
  const mx=Number($('#sp-max').value)||0;
  if(mx>0)payload.max_tokens=mx;
  try{
    const r=await fetch('/api/chat'+(ct.target?'?target='+encodeURIComponent(ct.target):''),{method:'POST',headers:{'Content-Type':'application/json','X-IC':'1'},signal:AC.signal,
      body:JSON.stringify(payload)});
    if(r.status===401){authRedirect();throw new Error('session expired, signing in again')}
    if(!r.ok){hadErr=true;const d=await errText(r);ans.innerHTML='<span style="color:var(--err)">'+esc(/no model/i.test(d)?'No model running. Load one first.':'error: '+d)+'</span>'}
    else{
      const rd=r.body.getReader(),dec=new TextDecoder();let sbuf='';
      for(;;){
        const it=await rd.read();if(it.done)break;
        sbuf+=dec.decode(it.value,{stream:true});
        const lines=sbuf.split('\n');sbuf=lines.pop();
        for(const ln of lines){
          if(ln.indexOf('data: ')!==0)continue;
          const d=ln.slice(6);if(d==='[DONE]')continue;
          try{
            const j=JSON.parse(d);
            if(t0===0)t0=performance.now();
            const dl=(j.choices&&j.choices[0]&&j.choices[0].delta)||{};
            if(dl.reasoning_content){buff+=dl.reasoning_content;
              let de=box.querySelector('details');
              if(!de){de=document.createElement('details');de.open=true;de.innerHTML='<summary>Reasoning trace</summary><div class="think"></div>';
                box.insertBefore(de,ans)}
              de.querySelector('.think').textContent=buff}
            if(dl.content){bufa+=dl.content;ans.innerHTML=md(bufa)}
            if(j.usage&&j.usage.completion_tokens)toks=j.usage.completion_tokens;
          }catch(e){}
        }
        $('#chat').scrollTop=1e9;
      }
    }
  }catch(e){
    if(e.name==='AbortError'){stopped=true;ans.innerHTML=md(bufa||buff||'(stopped)')}
    else{hadErr=true;ans.innerHTML='<span style="color:var(--err)">'+esc('error: '+e.message)+'</span>'}
  }
  const finalText=bufa||buff||'';
  const secs=Math.max(.001,(performance.now()-(t0||performance.now()))/1000);
  const tps=toks?(toks/secs).toFixed(1):Math.round((finalText.length/4)/secs);
  who.innerHTML='<span>Assistant</span><span class="tag mut">'+(stopped?'stopped · ':hadErr?'error · ':'')+tps+' tok/s · '+esc(ct.alias)+'</span>';
  STREAM=null;
  if(finalText&&!hadErr){
    box.insertAdjacentHTML('beforeend','<div class="bar"><button class="btn xs" data-regen="'+asstIdx+'">Regenerate</button><button class="btn xs" data-copy="'+esc(finalText)+'">Copy</button></div>');
    HIST.push({role:'assistant',content:finalText,reasoning:buff});
    // pagehide already stored a partial copy (page came back from bfcache): replace it.
    const fix=stream.saved&&CID?post('/api/chats/'+CID+'/truncate',{keep:asstIdx}).catch(()=>{}):Promise.resolve();
    fix.then(()=>post('/api/chats/append',{id:CID,model:ct.alias,role:'assistant',content:finalText,reasoning:buff}))
      .then(r=>{if(r&&r.id){CID=r.id;loadChatList()}}).catch(()=>{});
  }else if(hadErr){
    // Retry reuses Regenerate: it re-sends the user message right above this reply.
    box.insertAdjacentHTML('beforeend','<div class="bar"><button class="btn xs primary" data-regen="'+asstIdx+'">Retry</button></div>');
  }
  BUSY=false;AC=null;$('#stopbtn').style.display='none';drawChatTarget();ta.focus();
}

/* ============================== agents registry ============================== */
let AGSRC=null; // null = auto (panel first); 'panel' | 'avalon' | 'keyhole' | 'strata' | 'maya' pins the source
let AGRES='';  // last Apply's per-agent result rows, kept across post-Apply re-render
async function openAgentsDlg(source,keepResults){
  AGSRC=source||null;
  if(!keepResults)AGRES='';
  let d;try{d=await api('/api/agents')}catch(e){return toast('Failed: '+e.message,'err')}
  const reg=(d.registry&&d.registry.agents)||{};
  const srcs=d.sources||{};
  const tgts=d.targets||{};
  const selSrc=AGSRC||'auto';
  const targetFor=s=>{
    if(s==='auto')return d.running?{alias:d.running[0],port:d.running[1],source:d.running[3]||''}:null;
    return tgts[s]||null;
  };
  const fmtTarget=t=>t?(esc(t.alias)+' @ :'+t.port+(t.source?' ('+esc(t.source)+')':'')):'nothing running';
  const srcOpts=['auto','panel','avalon','keyhole','strata','maya'].map(s=>{
    const t=targetFor(s);
    const up=Boolean(t||(s!=='auto'&&srcs[s]));
    return '<option value="'+s+'"'+(s===selSrc?' selected':'')+'>'+s
      +(s==='auto'?' (first running)':(up?(t?' · '+t.alias+' @ :'+t.port:' · running'):' · stopped'))+'</option>';
  }).join('');
  const curT=targetFor(selSrc);
  const srcOk=selSrc==='auto'?Boolean(d.running):Boolean(srcs[selSrc]);
  const rows=d.agents.map(a=>{
    const r=reg[a.id];
    return '<label class="frow"><input type="checkbox" class="agchk" value="'+esc(a.id)+'"'+(r?' checked':'')+'>'
      +'<span style="flex:1;min-width:0"><b>'+esc(a.label)+'</b>'
      +(r?' <span class="tag ok">'+esc(r.alias)+'@'+r.port+' · '+esc(ago(r.synced_at))+'</span>':'')
      +'<br><span class="hint mono">'+esc(a.hint||'')+'</span></span></label>';
  }).join('');
  const dlg=$('#agentsdlg');
  $('#ag-body').innerHTML='<p style="margin:0 0 8px;color:var(--fg-2)">Writes each selected agent config to point at <b id="ag-target">'+fmtTarget(curT)+'</b>.</p>'
    +'<div style="display:flex;gap:8px;align-items:center;margin:0 0 8px"><label class="hint" for="ag-src">Source</label>'
    +'<select id="ag-src" style="flex:1">'+srcOpts+'</select>'
    +'<button type="button" class="btn xs" id="ag-all">All</button>'
    +'<button type="button" class="btn xs" id="ag-none">None</button></div>'
    +'<p class="hint'+(srcOk?' hide':'')+'" id="ag-src-warn" style="margin:0 0 8px;color:var(--warn,#c80)">'
    +(srcOk?'':(selSrc==='auto'?'No server is running — start an engine first.':'The '+esc(selSrc)+' server isn’t running — start it on its tab, or pick another source.'))+'</p>'
    +agProxyRow(d.proxy)
    +'<div style="max-height:42vh;overflow:auto">'+rows+'</div>'
    +'<div id="agres" style="margin-top:10px">'+AGRES+'</div>';
  $('#ag-src').addEventListener('change',e=>{
    const v=e.target.value;
    AGSRC=v==='auto'?null:v;
    const t=targetFor(v);
    $('#ag-target').innerHTML=fmtTarget(t);
    const w=$('#ag-src-warn');
    const ok=v==='auto'?Boolean(d.running):Boolean(srcs[v]);
    if(!ok){
      w.textContent=v==='auto'?'No server is running — start an engine first.':'The '+v+' server isn’t running — start it on its tab, or pick another source.';
      w.classList.remove('hide');
    }else w.classList.add('hide');
  });
  $('#ag-all').addEventListener('click',()=>$$('.agchk',$('#agentsdlg')).forEach(x=>x.checked=true));
  $('#ag-none').addEventListener('click',()=>$$('.agchk',$('#agentsdlg')).forEach(x=>x.checked=false));
  if(!dlg.open)dlg.showModal();
  if(keepResults&&AGRES){const ar=$('#agres');if(ar)ar.scrollIntoView({block:'nearest'});}
}
$('#agentsbtn').addEventListener('click',()=>openAgentsDlg(null,false));
$('#avalonagentsbtn').addEventListener('click',()=>openAgentsDlg('avalon',false));
$('#strataagentsbtn').addEventListener('click',()=>openAgentsDlg('strata',false));
$('#mayaagentsbtn').addEventListener('click',()=>openAgentsDlg('maya',false));
$('#ag-apply').addEventListener('click',async()=>{
  const apply=$('#ag-apply');
  const picks=$$('.agchk',$('#agentsdlg')).filter(x=>x.checked).map(x=>x.value);
  if(!picks.length){
    const ar=$('#agres');
    if(ar){ar.innerHTML='<div class="frow" style="cursor:default"><span class="tag warn">select</span><span class="p">Pick at least one agent checkbox above, then click Apply.</span></div>';ar.scrollIntoView({block:'nearest'});}
    return toast('Pick at least one agent','warn');
  }
  apply.disabled=true;apply.textContent='Applying…';
  let r;try{r=await post('/api/agents/sync',{agents:picks,source:AGSRC||'auto',proxy:Boolean($('#ag-proxy')&&$('#ag-proxy').checked)})}
  catch(e){
    apply.disabled=false;apply.textContent='Apply';
    const ar=$('#agres');
    if(ar){ar.innerHTML='<div class="frow" style="cursor:default"><span class="tag err">error</span><span class="p">'+esc(e.message)+'</span></div>';ar.scrollIntoView({block:'nearest'});}
    return toast('Sync failed: '+e.message,'err',12000);
  }
  const rs=Object.keys(r.results).map(k=>r.results[k]);
  const okN=rs.filter(v=>v.ok).length;
  AGRES='<div class="hint" style="margin-bottom:4px">Registered <b>'+okN+' of '+picks.length+'</b> for <b>'+esc(r.alias)+' @ :'+r.port+'</b></div>'
    +Object.keys(r.results).map(k=>{const v=r.results[k];
    return '<div class="frow" style="cursor:default"><span class="tag '+(v.ok?'ok':'err')+'">'+(v.ok?'ok':'fail')+'</span>'
      +'<span class="p" title="'+esc(v.detail)+'">'+esc(k)+' — '+esc(v.detail)+'</span></div>'}).join('');
  apply.disabled=false;apply.textContent='Apply';
  toast('Registered '+okN+' of '+picks.length+' agent'+(picks.length>1?'s':''), okN===picks.length?'ok':(okN===0?'err':'warn'), 8000);
  openAgentsDlg(AGSRC,true);  // re-render so the registry tags show the new alias/port
  pollStatus();
});

/* ============================== strata ============================== */
let STLOGTEXT='',STPRESETS=[];
async function loadStrataProfiles(){
  const card=$('#strataprofcard');
  let d;try{d=await api('/api/strata/profiles')}catch(e){card.classList.add('hide');return}
  if(!d||!d.unit_found||!(d.profiles||[]).length){card.classList.add('hide');return}
  card.classList.remove('hide');
  $('#stprofunit').textContent=d.unit+' · '+(d.state||'?');
  $('#stproflist').innerHTML=d.profiles.map(p=>`<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
    <button class="btn xs ${p.active?'primary':''}" data-stprof="${esc(p.name)}" ${p.active||!p.valid?'disabled':''} aria-label="Serve ${esc(p.name)}">${p.active?'Serving':'Switch'}</button>
    <code>${esc(p.name)}</code><span class="tag mut">${esc(p.model||'?')}</span>
    ${p.context?`<span class="tag mut">${esc(p.context)} ctx</span>`:''}${p.default?'<span class="tag ok">default</span>':''}</div>`).join('');
}
document.addEventListener('click',async ev=>{
  const b=ev.target.closest('[data-stprof]');if(!b)return;
  const name=b.dataset.stprof;
  if(!await confirmDlg('Switch server profile','Restart <b>strata-server</b> with <code>'+esc(name)+'</code>? Requests in flight are cut.','Switch',true))return;
  document.querySelectorAll('[data-stprof]').forEach(x=>x.disabled=true);b.textContent='Switching…';
  try{await post('/api/strata/profiles/switch',{name});toast(`strata-server now serves ${name}`,'ok')}
  catch(e){toast('Switch failed: '+(e.message||e),'err')}
  loadStrataProfiles();setTimeout(loadStrata,4000);
});
async function loadStrata(){
  try{
    const s=await api('/api/strata/status');STRATA=s;drawStrata(s);drawHeader();drawChatTarget();
    if(s.running)loadStrataKey();
    else $('#stratakeychip').classList.add('hide');
  }catch(e){}
}
function drawStrata(s){
  const chip=$('#stratchip');
  chip.textContent=!s.installed?'not installed':s.running?(s.health==='ready'?'serving · ready':'starting…'):'stopped';
  chip.className='tag '+(s.running?(s.health==='ready'?'ok':'warn'):(s.installed?'mut':'err'));
  $('#stratainstall').classList.toggle('hide',!!s.installed);
  if(!s.installed)$('#stratainstcmd').textContent=s.install_cmd||'';
  $('#stratadetail').innerHTML=s.installed?
    [['bin',s.bin||''],['health',s.health||''],['port',s.port?':'+s.port:'—']]
      .concat(s.model?[['model',s.model]]:[],s.preset?[['preset',s.preset]]:[],s.version?[['version',s.version]]:[])
      .map(kv=>'<span class="tag">'+esc(kv[0])+' <b>'+esc(kv[1])+'</b></span>').join('')
    +(s.raw?'<details style="margin-top:6px"><summary class="hint">raw strata launch --status output</summary><pre class="log" style="max-height:200px">'+esc(s.raw)+'</pre></details>':'')
    :'<span class="hint">'+esc(s.note||'')+'</span>';
  $('#stratastopbtn').disabled=!(s.running);
  const p=stLastPreset(),sb=$('#st-start');
  sb.classList.toggle('hide',!(s.installed&&!s.running&&p));
  if(p)sb.textContent='Start '+p.name;
}
function stLastPreset(){
  return STPRESETS.length?[...STPRESETS].sort((a,b)=>String(b.last_used||'').localeCompare(String(a.last_used||'')))[0]:null;
}

async function pollStrataTelemetry(){
  const card=$('#stratametricscard');
  if(!(STRATA&&STRATA.running)){card.classList.add('hide');return;}
  try{
    const d=await api('/api/strata/telemetry');
    if(!d.ready||!d.metric_keys||!d.metric_keys.length){card.classList.add('hide');return;}
    card.classList.remove('hide');
    $('#st-metrics-chip').textContent=':'+d.port+' · '+d.metric_keys.length+' metrics';
    const keys=d.metric_keys.slice(0,18);
    $('#st-metrics').innerHTML=keys.map(k=>{
      const v=d.metrics[k];
      const fmt=Number.isInteger(v)?n0(v):Number(v).toFixed(2);
      return '<span class="tag">'+esc(k)+' <b>'+esc(fmt)+'</b></span>';
    }).join('');
  }catch(e){card.classList.add('hide')}
}
function stForm(){
  const sets=$('#st-set').value.trim().split(/\s+/).filter(x=>x.includes('='));
  return {
    preset:$('#st-preset').value||null,family:$('#st-family').value||null,
    model:$('#st-model').value.trim()||null,model_path:$('#st-modelpath').value.trim()||null,
    context:$('#st-context').value||null,kv:$('#st-kv').value||null,
    parallel:Number($('#st-parallel').value)||null,vision:$('#st-vision').value||null,
    mtp:$('#st-mtp').value||null,drafting:$('#st-drafting').value||null,
    gpu:$('#st-gpu').value.trim()||null,tune:$('#st-tune').value||null,
    retune:$('#st-retune').checked,access:$('#st-access').value||null,
    port:Number($('#st-port').value)||null,no_api_key:$('#st-nokey').checked,
    new_key:$('#st-newkey').checked,save_preset:$('#st-savepreset').value.trim()||null,
    restart:$('#st-restart').checked,set_:sets.length?sets:null
  };
}
// POSIX shell quoting for the copyable preview (model paths often contain spaces).
function shq(v){
  v=String(v);
  if(v==='')return "''";
  if(/^[A-Za-z0-9_@%+=:,.\/-]+$/.test(v))return v;
  return "'"+v.replace(/'/g,"'\\''")+"'";
}
function stPreview(){
  const f=stForm();let c='strata launch';
  if(!f.access&&MODEL_HOST_STATE.lan)f.access='lan';
  const map={preset:'--preset',family:'--family',model:'--model',model_path:'--model-path',
             context:'--context',kv:'--kv',vision:'--vision',mtp:'--mtp',drafting:'--drafting',
             gpu:'--gpu',tune:'--tune',access:'--access',save_preset:'--save-preset'};
  for(const k in map)if(f[k])c+=' '+map[k]+' '+shq(f[k]);
  if(f.parallel)c+=' --parallel '+f.parallel;
  if(f.port)c+=' --port '+f.port;
  (f.set_||[]).forEach(kv=>c+=' --set '+shq(kv));
  if(f.retune)c+=' --retune';
  if(f.no_api_key)c+=' --no-api-key';
  if(f.new_key)c+=' --new-key';
  if(f.restart)c+=' --restart';
  c+=' --yes --no-tui';
  $('#st-cmd').textContent=c;
}
$$('#strataformcard input,#strataformcard select').forEach(el=>el.addEventListener('input',stPreview));
function ctxWord(n){n=Number(n);if(!n||n<=0)return '';
  if(n%(1024*1024)===0)return (n/(1024*1024))+'m';
  if(n%1024===0)return (n/1024)+'k';
  return String(n)}
function stApplyPreset(p){
  // Fill the form from a preset's own saved fields so "Launch options…" reflects the setup
  // that exists, instead of starting blank and letting strata pick a model to download.
  if(!p||!p.name)return;
  const setV=(id,v)=>{if(v!==undefined&&v!==null&&v!=='')$(id).value=String(v)};
  const setSel=(id,v)=>{const el=$(id);if(v===undefined||v===null||v==='')return;
    if([...el.options].some(o=>o.value===String(v)))el.value=String(v)};
  $('#st-preset').value=p.name;
  setSel('#st-family',p.family);
  setV('#st-model',p.model);
  setV('#st-modelpath',p.model_path);
  setSel('#st-context',ctxWord(p.context));
  setSel('#st-kv',p.kv);
  setSel('#st-parallel',p.parallel);
  setSel('#st-vision',p.vision);
  setSel('#st-mtp',p.mtp);
  setSel('#st-drafting',p.drafting);
  setV('#st-gpu',typeof p.gpus==='string'||typeof p.gpus==='number'?p.gpus:(p.gpus&&p.gpus.join?p.gpus.join(','):''));
  setSel('#st-tune',p.tune);
  setSel('#st-access',p.access);
  setV('#st-port',p.port);
  stPreview();
}
const stApplyPresetByName=n=>stApplyPreset(STPRESETS.find(p=>p.name===n));
$('#st-preset').addEventListener('change',()=>stApplyPresetByName($('#st-preset').value));
$('#st-toggleform').addEventListener('click',()=>{
  $('#strataformcard').classList.toggle('hide');
  if(!$('#strataformcard').classList.contains('hide')&&!$('#st-preset').value)
    stApplyPreset(stLastPreset());
  else stPreview();
});
$('#st-copycmd').addEventListener('click',()=>copy($('#st-cmd').textContent,'Strata command'));
$('#stratacopyinst').addEventListener('click',()=>copy($('#stratainstcmd').textContent,'Install command'));
async function loadStrataPresets(){
  if(!$('#st-presets'))return;
  try{
    const d=await api('/api/strata/presets');
    const ps=(d.presets||[]).map(p=>typeof p==='string'?{name:p}:(p&&p.name?p:null)).filter(Boolean);
    STPRESETS=ps;
    const xSvg='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:11px;height:11px"><path d="M18 6L6 18M6 6l12 12"/></svg>';
    $('#st-presets').innerHTML=ps.length?ps.map(p=>'<span class="tag">'+esc(p.name)
      +(p.context?' · '+esc(p.context):'')+(p.model?' · '+esc(p.model):'')
      +' <button class="btn xs" data-stp="'+esc(p.name)+'" data-act="use">Use</button>'
      +' <button class="btn xs danger" data-stp="'+esc(p.name)+'" data-act="del" title="Delete preset" aria-label="Delete preset">'+xSvg+'</button></span>').join('')
      :'<span class="hint">'+(d.error?(/not found/i.test(d.error)?'Install Strata to see its presets here.':'Could not list Strata presets: '+esc(d.error)):'No saved presets yet. Name one in the launch form to save this exact configuration.')+'</span>';
    const sel=$('#st-preset'),cur=sel.value;
    sel.innerHTML='<option value="">(none)</option>'+ps.map(p=>'<option value="'+esc(p.name)+'">'+esc(p.name)+'</option>').join('');
    if(ps.some(p=>p.name===cur))sel.value=cur;
    if(STRATA)drawStrata(STRATA);
  }catch(e){}
}
$('#st-refreshpresets').addEventListener('click',loadStrataPresets);
$('#st-presets').addEventListener('click',async e=>{
  const b=e.target.closest('[data-stp]');if(!b)return;
  if(b.dataset.act==='use'){stApplyPresetByName(b.dataset.stp);toast('Preset '+b.dataset.stp+' loaded','ok')}
  else{
    if(!await confirmDlg('Delete preset','Delete Strata preset <b>'+esc(b.dataset.stp)+'</b>?','Delete',true))return;
    try{await post('/api/strata/presets/delete',{name:b.dataset.stp});loadStrataPresets();toast('Preset deleted','ok')}
    catch(err){toast('Delete failed: '+err.message,'err',8000)}
  }
});
function stOut(txt){const o=$('#st-out');o.classList.remove('hide');o.textContent=txt}
$('#st-plan').addEventListener('click',async()=>{
  const b=$('#st-plan');b.disabled=true;b.textContent='Planning…';
  try{
    const r=await post('/api/strata/launch',Object.assign(stForm(),{plan:true}));
    stOut(r.json?JSON.stringify(r.json,null,1):(r.raw||r.error||'(empty plan)'));
  }catch(e){stOut('Plan failed: '+e.message)}
  b.disabled=false;b.textContent='Preview plan (read-only)';
});
// What Strata's read-only plan says about a launch: {refuse} | {local} | {msg}.
function stPlanVerdict(r){
  const j=r.json||{},e=j.error;
  if(r.ok===false&&e)return {refuse:typeof e==='string'?e:(e.message||'Strata refused this model')};
  if(r.ok===false)return {msg:'Strata could not check this launch first: '+(r.error||r.raw||'no answer')+'. Launch anyway?'};
  const p=j.plan||{},m=p.model||{},d=p.download||{};
  if(m.own_files||d.gb===0)return {local:true};
  const gb=d.gb!=null?d.gb:m.model_gb;
  return {msg:(m.title||'The model')+' is not complete on this machine, so Strata will download '+(gb!=null?gb+' GB':'what is missing')+'. Download it and load the server?'};
}
async function stLaunchConfirm(form,btn,name){
  const old=btn&&btn.textContent,say=t=>{if(btn)btn.textContent=t};
  if(btn)btn.disabled=true;
  try{
    // Read-only plan first: it names a refusal or a download before anything is stopped or loaded.
    say('Checking plan…');
    const v=stPlanVerdict(await post('/api/strata/launch',Object.assign({},form,{plan:true})));
    if(v.refuse)throw new Error(v.refuse);
    if(v.msg&&!await confirmDlg('Launch Strata',esc(v.msg),'Launch',true))throw cancelled();
    let body=form;
    if(STRATA&&STRATA.running&&!form.restart&&!form.port){
      if(!await confirmDlg('Replace the Strata model','Stop <b>'+esc(STRATA.model||'the running model')+'</b> and load <b>'+esc(name||form.preset||form.model||'the new one')+'</b>?<br><br>Requests in flight are interrupted.','Stop & load',true))throw cancelled();
      body=Object.assign({},form,{restart:true});
    }
    say('Launching…');
    // The call returns when Strata serves; say so if it is taking a while (a refusal comes at once).
    const r=await withConflictRetry(()=>{
      const t=setTimeout(()=>toast('Strata is loading '+(name||form.preset||'the model')+'. This can take a few minutes.','ok',6000),1500);
      return post('/api/strata/launch',body).finally(()=>clearTimeout(t));
    });
    if(r.state){STRATA=r.state;drawStrata(STRATA)}
    toast('Strata launched'+(name||form.preset?': '+(name||form.preset):'')+(r.moved_port?' on port '+r.moved_port+', because another program uses 8080':''),'ok',r.moved_port?9000:undefined);
    pollStatus(true);loadStrataPresets();
  }catch(e){if(!btn)throw e;if(!e.cancelled)toast('Strata launch failed: '+e.message,'err',15000)}
  finally{if(btn){btn.disabled=false;btn.textContent=old}}
}
$('#st-launch').addEventListener('click',()=>stLaunchConfirm(stForm(),$('#st-launch')));
$('#st-start').addEventListener('click',()=>{
  const p=stLastPreset();
  if(p)stLaunchConfirm({preset:p.name},$('#st-start'));
});
$('#stratastopbtn').addEventListener('click',async()=>{
  if(!await confirmDlg('Stop Strata','Unload the Strata model?','Stop',true))return;
  USER_STOP_AT=Date.now();
  try{const r=await post('/api/strata/stop');STRATA=r.state;drawStrata(STRATA);pollStatus(true);toast('Strata stopped','ok')}
  catch(e){toast('Stop failed: '+e.message,'err',8000)}
});
$('#stratadoctor').addEventListener('click',async()=>{
  const b=$('#stratadoctor');b.disabled=true;b.textContent='Doctor running…';
  try{const d=await api('/api/strata/doctor');$('#strataformcard').classList.remove('hide');stOut(d.raw||d.error||'(no output)')}
  catch(e){toast('Doctor failed: '+e.message,'err')}
  b.disabled=false;b.textContent='Run doctor';
});
$('#strataupdate').addEventListener('click',()=>{setTab('settings');loadUpdates(true)});
$('#stratakeychip').addEventListener('click',async()=>{
  const c=$('#stratakeychip');
  if(c.dataset.open==='1')return;
  if(c.dataset.revealed==='1'){c.textContent='key '+(c.dataset.masked||'')+' (click to reveal)';c.dataset.revealed='0';return}
  try{const k=await api('/api/strata/key?reveal=1');if(k.key){c.textContent='key '+k.key+' (click to hide)';c.dataset.revealed='1';
    try{await navigator.clipboard.writeText(k.key);toast('API key copied','ok')}catch(e){}}}
  catch(e){toast('Could not read key: '+e.message,'err')}
});
async function loadStrataKey(){
  try{
    const k=await api('/api/strata/key');
    const c=$('#stratakeychip');
    if(k.key_set){
      c.dataset.masked=k.masked;c.dataset.open='0';c.style.cursor='pointer';
      if(c.dataset.revealed!=='1')c.textContent='key '+k.masked+' (click to reveal)';
      c.setAttribute('aria-label','Strata API key, click to reveal and copy');
      c.classList.remove('hide');
    }else if(k.open){
      c.dataset.open='1';c.dataset.revealed='0';c.style.cursor='default';
      c.textContent='no API key (open)';c.title=k.note||'';
      c.setAttribute('aria-label','Strata server has no API key');
      c.classList.remove('hide');
    }else c.classList.add('hide');
  }catch(e){}
}
function paintFilteredLog(el,text,filterId,autoId,countId){
  const f=($(filterId)&&$(filterId).value||'').trim().toLowerCase();
  const lines=text?text.split('\n'):[];
  const shown=lines.filter(l=>!f||l.toLowerCase().includes(f));
  const html=shown.map(l=>{
    const e=esc(l);
    if(/error|failed|exception|abort|refused/i.test(l))return '<span class="e">'+e+'</span>';
    if(/warn/i.test(l))return '<span class="w">'+e+'</span>';
    return e;
  }).join('\n');
  if(el.innerHTML!==html){const nb=nearBottom(el);el.innerHTML=html;if((!autoId||$(autoId).checked)&&nb)el.scrollTop=1e9;}
  if(countId&&$(countId))$(countId).textContent=lines.length?shown.length+' / '+lines.length+' lines':'';
}
async function refreshStrataLog(){
  try{const d=await api('/api/strata/log');STLOGTEXT=d.log||'';paintFilteredLog($('#stratalog'),STLOGTEXT,'#stlogfilter','#stlogauto','#stlogn')}catch(e){}
}
$('#stlogfilter').addEventListener('input',()=>paintFilteredLog($('#stratalog'),STLOGTEXT,'#stlogfilter','#stlogauto','#stlogn'));
$('#stlogauto').addEventListener('change',()=>{if($('#stlogauto').checked)$('#stratalog').scrollTop=1e9});
$('#stlogcopy').addEventListener('click',()=>copy(STLOGTEXT,'Strata log'));

/* ============================== avalon & optimizer ============================== */
// "loading 40% · 1m 20s"
const avLoading=()=>AV.state==='down'?'not answering':'loading'+(AV.progress!=null?' '+AV.progress+'%':'…')+(AV.pid?' · '+fmtUp(AV.uptime||0):'');
let ASEL=null,ALIST=[],AVSNAPS=[],AVLOGTEXT='',AV_PROF_SIG='',AV_TGT_SIG='',AV_SNAP_SIG='';
async function loadAvalon(forceAux){
  try{
    ALIST=await api('/api/avalon/profiles');AV=await api('/api/avalon/status');
    if(!ASEL||!ALIST.some(p=>p.key===ASEL))ASEL=(AV&&AV.running&&AV.profile)||'';
    if(!ASEL&&ALIST.length)ASEL=(ALIST.find(p=>p.suggested)||ALIST[0]).key;
    const pSig=JSON.stringify({s:ASEL,r:AV.running,p:AV.profile,a:ALIST.map(x=>[x.key,x.available,x.label,x.warning,x.desc])});
    if(pSig!==AV_PROF_SIG){
      AV_PROF_SIG=pSig;
      $('#avalonprofiles').innerHTML=ALIST.map(p=>'<label class="frow" style="align-items:flex-start;padding:10px 11px">'
        +'<input type="radio" name="sprof" value="'+esc(p.key)+'"'+(p.key===ASEL?' checked':'')+(p.available?'':' disabled')+'>'
        +'<span style="flex:1;min-width:0"><b>'+esc(p.label)+'</b>'
        +(p.suggested&&p.available?' <span class="tag mut">suggested</span>':'')
        +(AV.running&&AV.profile===p.key?' <span class="tag ok">running</span>':'')
        +(p.available?'':' <span class="tag err">config missing</span>')
        +'<br><span class="hint">'+esc(p.desc)+'</span><br>'+(p.warning?'<span class="hint" style="color:var(--warning)">'+esc(p.warning)+'</span>':'<span class="tag ok" style="margin-top:4px">'+esc(p.speed)+'</span>')+'</span></label>').join('');
      $$('#avalonprofiles input[name=sprof]').forEach(r=>r.addEventListener('change',async()=>{ASEL=r.value;delete $('#avalontunebox').dataset.loaded;await loadAvalon();previewAvalonTune()}));
    }
    const c=$('#avalonchip');
    c.textContent=AV.running?(AV.state==='ready'?'avalon · ready':'avalon · '+avLoading()):'avalon · stopped';
    c.className='tag '+(AV.running?(AV.state==='ready'?'ok':'warn'):'mut');
    $('#avalondetail').innerHTML=AV.running
      ?[['pid',AV.pid||'?'],AV.adopted?['source','adopted']:null,['up',fmtUp(AV.uptime||0)],
        ['ctx',AV.max_context?n0(AV.max_context):'…'],['port',':'+(AV.port||8086)]]
        .filter(Boolean).map(kv=>'<span class="tag">'+esc(kv[0])+' <b>'+esc(kv[1])+'</b></span>').join('')
        +(AV.model?'<span class="tag mut">'+esc(AV.model)+'</span>':'')
      :'<span class="hint">Avalon is stopped. Choose a profile below and press Start.</span>';
    $('#avalonstart').disabled=!ASEL||!ALIST.some(p=>p.key===ASEL&&p.available);
    $('#avalonstop').disabled=!AV.running;
    const tp=ALIST.find(p=>p.key===ASEL);
    if(tp&&tp.saved&&!$('#avalontunebox').dataset.loaded){
      $('#avalontunebox').dataset.loaded='1';
      setAvalonTuneForm(tp.saved);
    }
    const selProf=ALIST.find(p=>p.key===ASEL);
    if(selProf&&selProf.cmd_preview&&!$('#avcmdpreview').textContent)$('#avcmdpreview').textContent=selProf.cmd_preview;
    drawHeader();drawChatTarget();
    if(forceAux||!AV_SNAP_SIG)loadAvalonSnaps();
    if(forceAux||!AV_TGT_SIG)loadAvalonTargets();
  }catch(e){}
}
function syncAvCtxLabel(){
  const v=Number($('#av-ctx').value)||0;
  $('#av-ctx-lbl').textContent=v?n0(v)+' tok':'default';
}
function getAvalonTuneForm(){
  const num=v=>{const s=String(v).trim();if(s==='')return null;const n=Number(s);return isNaN(n)?null:n};
  return {
    profile:ASEL||'flagship',
    ctx:Number($('#av-ctx').value)||0,
    batch:num($('#av-batch').value),
    ubatch:num($('#av-ubatch').value),
    ctk:$('#av-ctk').value,
    ctv:$('#av-ctv').value,
    draft_n:num($('#av-draft').value),
    ubd:num($('#av-ubd').value),
    parallel:Number($('#av-np').value)||0,
    device:$('#av-device').value||null,
    ngl:num($('#av-ngl').value),
    n_cmoe:num($('#av-cmoe').value),
    fa:$('#av-fa').value||null,
    threads:num($('#av-threads').value),
    mlock:$('#av-mlock').value==='on'?true:null
  };
}
function setAvalonTuneForm(t){
  const v=x=>(x==null||x==='')?'':String(x);
  $('#av-ctx').value=String(t.ctx||0);
  syncAvCtxLabel();
  $('#av-batch').value=v(t.batch);
  $('#av-ubatch').value=v(t.ubatch);
  $('#av-ctk').value=t.ctk||'';
  $('#av-ctv').value=t.ctv||'';
  $('#av-draft').value=v(t.draft_n);
  $('#av-ubd').value=v(t.ubd);
  $('#av-np').value=String(t.parallel||0);
  $('#av-device').value=t.device||'ROCm0';
  $('#av-ngl').value=v(t.ngl);
  $('#av-cmoe').value=v(t.n_cmoe);
  $('#av-fa').value=t.fa||'';
  $('#av-threads').value=v(t.threads);
  $('#av-mlock').value=t.mlock?'on':'';
}
async function previewAvalonTune(){
  syncAvCtxLabel();
  try{
    const r=await post('/api/avalon/tune',Object.assign(getAvalonTuneForm(),{preview:true}));
    $('#avcmdpreview').textContent=r.cmd_preview||'';
  }catch(e){}
}
$('#avalontunebtn').addEventListener('click',()=>{
  const box=$('#avalontunebox');box.classList.toggle('hide');
  if(!box.classList.contains('hide'))previewAvalonTune();
});
$$('#avalontunebox input, #avalontunebox select').forEach(el=>el.addEventListener('change',previewAvalonTune));
$('#av-optpick').addEventListener('change',e=>{
  const k=e.target.value;if(!k)return;
  if(k==='speed'){ASEL='prefast';setAvalonTuneForm({ctx:65536,batch:2048,ubatch:512,ctk:'q8_0',ctv:'q8_0',draft_n:4,ubd:512,parallel:1});}
  else if(k==='balanced'){ASEL='compact';setAvalonTuneForm({ctx:65536,batch:2048,ubatch:512,ctk:'q8_0',ctv:'q8_0',draft_n:3,ubd:512,parallel:1});}
  else if(k==='max_ctx'){ASEL='flagship';setAvalonTuneForm({ctx:131072,batch:2048,ubatch:512,ctk:'q8_0',ctv:'q8_0',draft_n:0,ubd:0,parallel:1});}
  else{setAvalonTuneForm({});}
  e.target.value='';previewAvalonTune();loadAvalon();
});
$('#avcopycmd').addEventListener('click',()=>copy($('#avcmdpreview').textContent,'Avalon command'));
$('#avsavetune').addEventListener('click',async()=>{
  try{await post('/api/avalon/tune',getAvalonTuneForm());toast('Avalon tuning saved','ok');loadAvalon();}
  catch(e){toast('Failed: '+e.message,'err')}
});
$('#avapplystart').addEventListener('click',async()=>{
  try{await post('/api/avalon/tune',getAvalonTuneForm());$('#avalonstart').click();}
  catch(e){toast('Failed: '+e.message,'err')}
});
/* ---- keyhole ---- */
let KHM=null,KHLOGTEXT='';
async function loadKeyhole(models){
  try{
    KH=await api('/api/keyhole/status');
    if(models||!KHM)KHM=await api('/api/keyhole/models');
  }catch(e){$('#kh-chip').textContent='unavailable';return}
  drawKeyhole();drawHeader();drawChatTarget();
}
function drawKeyhole(){
  const c=$('#kh-chip'),on=KH.running,le=KH.last_exit,list=KHM.models,ms=$('#kh-model'),cs=$('#kh-ctx');
  c.textContent=!KH.installed?'not installed':!on?'stopped':KH.state==='ready'?'ready':KH.state==='down'?'not answering':'loading';
  c.className='tag '+(on?(KH.state==='ready'?'ok':'warn'):'mut');
  $('#kh-detail').innerHTML=on?['Model: <b>'+esc(KH.model)+'</b>','Conversation length: <b>'+n0(KH.ctx)+'</b>','Word-guessing helper: <b>'+(KH.draft?'on':'off')+'</b>','Faster reading: <b>'+(KH.fast?'on':'off')+'</b>','Port: <b>'+KH.port+'</b>','Running for: <b>'+fmtUp(KH.uptime)+'</b>'].map(x=>'<span class="tag">'+x+'</span>').join('')
    :!KH.installed?'<span class="hint">Keyhole is not installed. It is the fastest engine for Qwen4 35B and Muse Glimmer 1.5 on a 16 GB or larger AMD card. <button class="btn xs" id="kh-setup">Open Engine setup</button></span>'
    :le?'<span class="tag err">It stopped by itself: '+esc(exitHeadline(le).slice(0,220))+'</span>'+(le.note?'<span class="hint">'+esc(le.note)+'</span>':''):'<span class="hint">Keyhole is stopped. It places the model on your card by itself: just press Start.</span>';
  const mo=list.map(m=>'<option value="'+esc(m.path)+'">'+esc(m.name)+' · '+esc(m.size_h)+'</option>').join('')||'<option value="">No Qwen4 35B or Muse Glimmer 1.5 model found</option>';
  if(ms._h!==mo){const v=ms.value||on&&KH.model_path;ms._h=mo;ms.innerHTML=mo;if(list.some(m=>m.path===v))ms.value=v}
  const co=KHM.ctx_choices.map(n=>'<option value="'+n+'">'+n0(n)+' tokens</option>').join('');
  if(cs._h!==co){cs._h=co;cs.innerHTML=co;cs.value=KHM.ctx}
  const m=list.find(x=>x.path===ms.value);
  const nh=!m?'':esc(m.note)+(m.draft?'':(m.note?'. ':'')+'The word-guessing helper for this model is missing, so it writes much more slowly. <button class="btn xs" id="kh-draft">Get it ('+(m.arch==='qwen4exp'?'2':'1.9')+' GB)</button>');
  const nb=$('#kh-note');if(nb._h!==nh){nb._h=nh;nb.innerHTML=nh}
  const fs=$('#kh-fast'),fk=KHM.can_fast+':'+KHM.fast+':'+!!(le&&le.note);
  if(fs._h!==fk){fs._h=fk;fs.checked=KHM.can_fast&&KHM.fast&&!(le&&le.note);fs.disabled=!KHM.can_fast}
  $('#kh-start').textContent=on?'Restart with these':'Start';
  $('#kh-start').disabled=!m||!KH.installed;$('#kh-stop').disabled=!on;
}
async function refreshKeyholeLog(){
  try{KHLOGTEXT=(await api('/api/keyhole/log')).log||'';paintFilteredLog($('#kh-log'),KHLOGTEXT,'#kh-logfilter','#kh-logauto','#kh-logn')}catch(e){}
}
$('#kh-model').addEventListener('change',drawKeyhole);
$('#kh-detail').addEventListener('click',e=>{if(e.target.id==='kh-setup')setTab('settings')});
$('#kh-note').addEventListener('click',e=>{if(e.target.id!=='kh-draft')return;
  const q=KHM.models.find(x=>x.path===$('#kh-model').value).arch==='qwen4exp';
  setupInstall(q?'keyhole':'keyhole-glimmer','auto','Download the word-guessing helper for '+(q?'Qwen4 35B (2 GB)':'Muse Glimmer 1.5 (1.9 GB)')+' into ~/keyhole? It is checked against the exact file this panel was tested with. It changes only how fast the model writes, not what.');
});
$('#kh-logfilter').addEventListener('input',()=>paintFilteredLog($('#kh-log'),KHLOGTEXT,'#kh-logfilter','#kh-logauto','#kh-logn'));
$('#kh-logauto').addEventListener('change',()=>{if($('#kh-logauto').checked)$('#kh-log').scrollTop=1e9});
$('#kh-logcopy').addEventListener('click',()=>copy(KHLOGTEXT,'Keyhole log'));
$('#kh-agents').addEventListener('click',()=>openAgentsDlg('keyhole',false));
$('#kh-proxy').addEventListener('click',e=>{e.preventDefault();setTab('requests')});
$('#kh-start').addEventListener('click',async()=>{
  const m=KHM.models.find(x=>x.path===$('#kh-model').value);if(!m)return;
  $('#kh-start').disabled=true;
  try{await khLaunch(m.path,m.name,Number($('#kh-ctx').value),m.note,KHM.can_fast?$('#kh-fast').checked:null)}
  catch(e){if(!e.cancelled)toast('Keyhole start failed: '+e.message,'err',12000)}
  loadKeyhole();
});
$('#kh-stop').addEventListener('click',async()=>{
  if(!await confirmDlg('Stop Keyhole','Stop the Keyhole server? Running requests will be interrupted.','Stop',true))return;
  USER_STOP_AT=Date.now();$('#kh-stop').disabled=true;
  try{const r=await post('/api/keyhole/stop');toast(r.stopped?'Keyhole stopped':'Stop requested, but the port is still busy. Check the log.',r.stopped?'ok':'warn')}
  catch(e){toast('Stop failed: '+e.message,'err')}
  loadKeyhole();
});

/* ---- avalon target picker ---- */
async function loadAvalonTargets(){
  try{
    const d=await api('/api/avalon/targets');
    const sig=JSON.stringify(d);
    if(sig===AV_TGT_SIG||document.activeElement===$('#avtargetsel'))return;
    AV_TGT_SIG=sig;
    const sel=$('#avtargetsel');
    sel.innerHTML=(d.targets||[]).map(t=>'<option value="'+esc(t.path)+'"'+(t.current?' selected':'')+'>'
      +esc(t.base)+(t.size_h?' · '+esc(t.size_h):'')+(t.shards>1?' · '+t.shards+' shards':'')+(t.draft?' · MTP':'')+'</option>').join('');
    $('#avtargetdraft').textContent=(d.note?d.note+' · ':'')+(d.has_draft?'MTP draft available':'no MTP draft for this model');
  }catch(e){}
}
$('#avtargetsel').addEventListener('change',async()=>{
  const v=$('#avtargetsel').value;
  try{
    const r=await post('/api/avalon/target',{model:v});
    toast('Avalon target: '+(r.base||'auto'),'ok');
    AV_TGT_SIG='';if(!(AV&&AV.running))ASEL=null;   // the new model may suit another profile
    delete $('#avalontunebox').dataset.loaded;loadAvalon(true);
  }catch(e){toast('Target change failed: '+e.message,'err');AV_TGT_SIG='';loadAvalonTargets();}
});
/* ---- one-click snapshots ---- */
async function loadAvalonSnaps(){
  try{
    const d=await api('/api/avalon/snapshots');
    AVSNAPS=d.snapshots||[];
    const sig=JSON.stringify(AVSNAPS);
    if(sig===AV_SNAP_SIG)return;
    AV_SNAP_SIG=sig;
    const el=$('#avsnaps');
    if(!AVSNAPS.length){el.innerHTML='<span class="hint">No saved launches yet. Tune the server above, then “Save current”.</span>';return;}
    const xSvg='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:12px;height:12px"><path d="M18 6L6 18M6 6l12 12"/></svg>';
    el.innerHTML=AVSNAPS.map(s=>'<div class="frow" style="padding:8px 10px;align-items:center;gap:10px">'
      +'<span style="flex:1;min-width:0"><b>'+esc(s.name)+'</b> <span class="tag mut">'+esc(s.profile)+'</span><br>'
      +'<span class="hint mono">'+esc(s.cmd||'')+'</span></span>'
      +'<button class="btn sm primary" data-snaplaunch="'+esc(s.id)+'">Launch</button>'
      +'<button class="btn xs danger" data-snapdel="'+esc(s.id)+'" title="Delete snapshot" aria-label="Delete snapshot">'+xSvg+'</button></div>').join('');
    $$('[data-snaplaunch]').forEach(b=>b.addEventListener('click',async()=>{
      b.disabled=true;
      try{await withConflictRetry(()=>post('/api/avalon/snapshots/launch',{id:b.dataset.snaplaunch}));toast('Avalon is starting. Large models take a few minutes.','ok');AV_TGT_SIG='';loadAvalon();}
      catch(e){if(!e.cancelled)toast('Launch failed: '+e.message,'err',12000)}
      b.disabled=false;
    }));
    $$('[data-snapdel]').forEach(b=>b.addEventListener('click',async()=>{
      const sn=AVSNAPS.find(x=>x.id===b.dataset.snapdel);
      if(!await confirmDlg('Delete launch','Delete saved launch <b>'+esc(sn?sn.name:b.dataset.snapdel)+'</b>?','Delete',true))return;
      try{await api('/api/avalon/snapshots/'+b.dataset.snapdel,{method:'DELETE'});AV_SNAP_SIG='';loadAvalonSnaps();}
      catch(e){toast('Delete failed: '+e.message,'err')}
    }));
  }catch(e){}
}
$('#avsnapsave').addEventListener('click',async()=>{
  const name=$('#avsnapname').value.trim();
  const f=getAvalonTuneForm();
  const prof=f.profile||ASEL||'flagship';
  delete f.profile;
  try{
    const r=await post('/api/avalon/snapshots',{name:name,profile:prof,tune:f});
    $('#avsnapname').value='';
    toast('Saved launch “'+(r.name||name)+'”','ok');
    AV_SNAP_SIG='';loadAvalonSnaps();
  }catch(e){toast('Save failed: '+e.message,'err')}
});
function paintInto(el,text){
  if(el.dataset.raw===text)return;el.dataset.raw=text;
  const nb=nearBottom(el);
  el.innerHTML=text.split('\n').map(l=>{
    const e=esc(l);
    if(/error|failed|exception|abort/i.test(l))return '<span class="e">'+e+'</span>';
    if(/warn/i.test(l))return '<span class="w">'+e+'</span>';
    return e}).join('\n');
  if(nb)el.scrollTop=1e9;
}
$('#avlogfilter').addEventListener('input',()=>paintFilteredLog($('#avalonlog'),AVLOGTEXT,'#avlogfilter','#avlogauto','#avlogn'));
$('#avlogauto').addEventListener('change',()=>{if($('#avlogauto').checked)$('#avalonlog').scrollTop=1e9});
$('#avlogcopy').addEventListener('click',()=>copy(AVLOGTEXT,'Avalon log'));
$('#avalonstart').addEventListener('click',async()=>{
  $('#avalonstart').disabled=true;
  try{await withConflictRetry(()=>post('/api/avalon/start',{profile:ASEL,tune:getAvalonTuneForm()}));toast('Avalon is starting','ok')}
  catch(e){if(!e.cancelled)toast('Start failed: '+e.message,'err',12000)}
  loadAvalon();
});
$('#avalonstop').addEventListener('click',async()=>{
  if(!await confirmDlg('Stop Avalon','Stop the Avalon server? Running requests will be interrupted.','Stop',true))return;
  USER_STOP_AT=Date.now();
  $('#avalonstop').disabled=true;
  try{const r=await post('/api/avalon/stop');toast(r.stopped?'Avalon stopped':'Stop requested — port still busy, check the log',r.stopped?'ok':'warn')}
  catch(e){toast('Stop failed: '+e.message,'err')}
  loadAvalon();
});
async function loadAvalonAccess(){
  try{
    const a=await api('/api/avalon/access');
    $('#avalonlan').checked=!!a.lan;
    const port=a.port||8086;
    const lanUrl='http://'+a.ip+':'+port+'/v1';
    const hasKey=!!a.api_key;
    $('#avalonaccess').innerHTML=a.lan
      ?'<span class="tag ok">LAN (0.0.0.0) · '+esc(lanUrl)+'</span>'
        +'<button class="btn sm" data-copy="'+esc(lanUrl)+'" data-copylabel="LAN URL">Copy LAN URL</button>'
        +(hasKey
          ?'<button class="btn sm" data-copy="'+esc(a.api_key)+'" data-copylabel="API key">Copy key</button>'
            +'<span class="tag mut mono" title="API key">'+esc(a.api_key.slice(0,6))+'…'+esc(a.api_key.slice(-4))+'</span>'
            +'<button class="btn sm" id="regen">New key</button>'
            +'<span class="hint">send as <code>Authorization: Bearer &lt;key&gt;</code></span>'
          :'<button class="btn sm" id="regen">Add API key</button>'
            +'<span class="hint">no API key required · click to protect LAN access with a bearer token</span>')
      :'<span class="tag mut">this machine only · http://127.0.0.1:'+port+'/v1</span>'
        +'<span class="hint">Turn on the switch above to expose it on the LAN.</span>';
    const rg=$('#regen');
    if(rg)rg.addEventListener('click',async()=>{
      if(hasKey&&!await confirmDlg('Rotate API key','Every LAN client must be updated with the new key.','Rotate',true))return;
      try{await post('/api/avalon/access/regenerate');loadAvalonAccess();toast(hasKey?'New key issued':'API key generated','ok')}
      catch(e){toast('Failed: '+e.message,'err')}});
  }catch(e){}
}
$('#avalonaccess').addEventListener('click',e=>{const b=e.target.closest('[data-copy]');if(b)copy(b.dataset.copy,b.dataset.copylabel||'API key')});
$('#avalonlan').addEventListener('change',async e=>{
  const on=e.target.checked;e.target.disabled=true;
  try{await post('/api/avalon/access',{lan:on});
    toast(on?'Avalon exposed on 0.0.0.0 (LAN) with an API key':'Avalon back to this machine only (127.0.0.1)','ok')}
  catch(err){toast('Failed: '+err.message,'err');e.target.checked=!on}
  e.target.disabled=false;loadAvalonAccess();loadAvalon();loadModelHost();
});

/* ============================== maya ============================== */
let MLIST=[],MSEL='';
function drawMaya(s,list){
  const chip=$('#mayachip');
  chip.textContent=s.running?(s.state==='ready'?'maya · ready':'maya · loading'):'maya · stopped';
  chip.className='tag '+(s.running?(s.state==='ready'?'ok':'warn'):'mut');
  const tel=s.telemetry||{};
  $('#m-state-tag').textContent=tel.active?'answering':(s.running?(s.state==='ready'?'ready':'loading'):'idle');
  $('#m-state-tag').className='tag '+(tel.active?'ok':(s.running&&s.state==='ready'?'acc':'mut'));
  $('#m-dec-tps').textContent=tel.decode_tps!=null?tel.decode_tps:'—';
  $('#m-dec-sub').textContent=tel.last_tokens?n0(tel.last_tokens)+' tokens last turn':'Waiting for log telemetry';
  $('#m-pre-tps').textContent=tel.prefill_tps!=null?tel.prefill_tps:'—';
  $('#m-vram').textContent=tel.vram_gb!=null?tel.vram_gb:'—';
  $('#m-exp-sub').textContent=tel.experts_vram!=null&&tel.experts_total
    ?'Experts in VRAM: '+n0(tel.experts_vram)+' / '+n0(tel.experts_total)+' ('+tel.experts_vram_pct+'%)'
    :'Experts in VRAM: —';
  const ctxVal=tel.context||s.ctx;
  $('#m-ctx').textContent=ctxVal?n0(ctxVal):'—';
  const loadParts=[];
  if(tel.load_s!=null)loadParts.push('loaded '+tel.load_s+'s');
  if(tel.warmup_s!=null)loadParts.push('warmup '+tel.warmup_s+'s');
  $('#m-load-sub').textContent=loadParts.length?loadParts.join(' · '):'Load / warmup: —';

  if(s.running){
    const mHost=s.host||'127.0.0.1';
    const mLanUrl=(mHost==='0.0.0.0'&&MODEL_HOST_STATE.ip&&MODEL_HOST_STATE.ip!=='127.0.0.1')
      ?('http://'+MODEL_HOST_STATE.ip+':'+s.port+'/v1'):'';
    const kvs=[
      ['alias',s.alias||s.model_name],
      ['engine',s.engine||'maya'],
      ['host',mHost],
      ['port',':'+s.port],
      s.pid?['pid',s.pid]:null,
      s.ctx?['ctx',n0(s.ctx)]:null,
      s.adopted?['source','adopted']:['up',fmtUp(s.uptime||0)],
      s.key_set?['key',s.key_masked]:null,
    ].filter(Boolean);
    $('#mayadetail').innerHTML=kvs.map(kv=>'<span class="tag'+(kv[0]==='host'&&kv[1]==='0.0.0.0'?' ok':'')+'">'+esc(kv[0])+' <b>'+esc(kv[1])+'</b></span>').join('')
      +(s.engine==='hy4'?'<span class="tag warn" title="Hy4 serves one request at a time">1 req/time</span>':'')
      +'<button class="btn xs" data-copy="http://127.0.0.1:'+s.port+'/v1">Copy base URL</button>'+proxyCopyBtn()
      +(mLanUrl?'<span class="tag ok">LAN · '+esc(mLanUrl)+'</span><button class="btn xs" data-copy="'+esc(mLanUrl)+'">Copy LAN URL</button>':'');
    if(s.state==='loading'){
      const up=s.uptime?fmtUp(s.uptime):'';
      $('#mayadetail').insertAdjacentHTML('afterbegin','<div class="maya-loading"><b>Loading '+esc(s.model_name||'')+(up?' · '+up:'')+'</b>'
        +(s.load_note?'<span class="hint">'+esc(s.load_note)+'</span>':'')
        +(s.memory_note?'<span class="maya-mem">'+esc(s.memory_note)+'</span>':'')+'</div>');
    }
  }else{
    const le=s.last_exit;
    $('#mayadetail').innerHTML=le&&le.error
      ?'<div class="maya-loading err"><b>'+esc(le.model_name||'Maya')+' stopped'+(le.uptime?' after '+fmtUp(le.uptime):'')+'</b><span class="mono">'+esc(le.error)+'</span><span class="hint">Full output in the engine log below.</span></div>'
      :'<span class="hint">Maya is stopped. Start a config below.</span>';
  }

  if(list){
    if(!MSEL||!list.some(c=>c.path===MSEL))MSEL=(s.running&&s.config_path)||'';
    if(!MSEL&&list.length)MSEL=(list.find(c=>c.available)||list[0]).path;
    if(!list.length){
      $('#mayaconfigs').innerHTML='<div class="empty"><b>No Project Maya configs found</b>Models on disk that Maya can run have a <b>Set up for Maya</b> button in the library.<br><button type="button" class="btn sm" data-goto="models" style="margin-top:8px">Open Models</button></div>';
    }else{
      $('#mayaconfigs').innerHTML=list.map(c=>{
        const isRun=s.running&&(s.config_path===c.path||s.config_id===c.id);
        const tags=[
          '<span class="tag">'+esc(c.engine.toUpperCase())+'</span>',
          c.quant?'<span class="tag acc">'+esc(c.quant)+'</span>':'',
          '<span class="tag mut">'+n0(c.ctx)+' ctx</span>',
          '<span class="tag mut">:'+esc(c.port)+'</span>',
          c.dir_size_h?'<span class="tag mut">'+esc(c.dir_size_h)+'</span>':'',
          c.mtp?'<span class="tag" title="Speculative drafting on'+(c.mtp_file?' with '+esc(String(c.mtp_file).split('/').pop()):' (the model\'s built-in MTP head)')+'">drafting</span>':'<span class="tag mut" title="--drafting off">no drafting</span>',
          c.reasoning_effort?'<span class="tag mut">think:'+esc(c.reasoning_effort)+'</span>':'',
          c.key_set?'<span class="tag mut mono" title="API key set (server-side)">key '+esc(c.key_masked)+'</span>':'',
          c.concurrency_note?'<span class="tag warn">'+esc(c.concurrency_note)+'</span>':'',
          isRun?'<span class="tag '+(s.state==='ready'?'ok':'warn')+'">'+(s.state==='ready'?'serving':'loading')+'</span>':'',
        ].filter(Boolean).join(' ');
        // refusal ablation: the default for requests that leave `ablate` out (live on the running model)
        const ab=c.ablate||{},abOn=isRun&&s.ablate?s.ablate.default:!!ab.default;
        const abHtml=ab.available
          ?'<label class="switch maya-ab" title="Refusal ablation: projects the model\'s refusal direction out of every answer. '
            +(isRun&&s.state==='ready'?'Applies now without a restart when it can; otherwise from the next start.':'Applies from the next start.')
            +' A request can still send ablate: true or false to override."><input type="checkbox" data-mablate'+(abOn?' checked':'')+'><span class="track"></span><span class="hint">Ablation</span></label>'
          :'';
        let act;
        if(isRun)act='<button class="btn sm danger" data-mact="stop">'+(s.state==='ready'?'Stop':'Cancel load')+'</button>';
        else if(!c.available)act='<span class="hint maya-miss" title="'+esc(c.missing||'')+'">Engine not built:<br><span class="mono">'+esc(String(c.missing||'').split('/').pop())+'</span></span>';
        else act='<button class="btn sm '+(s.running?'':'primary')+'" data-mact="'+(s.running?'switch':'start')+'">'+(s.running?'Switch to this':'Start')+'</button>';
        return '<div class="frow maya-cfg'+(isRun?' run':'')+(c.available?'':' off')+'" data-mpath="'+esc(c.path)+'" data-mname="'+esc(c.model_name)+'">'
          +'<span style="flex:1;min-width:0"><b>'+esc(c.model_name)+'</b> <span class="hint mono">'+esc(c.filename)+'</span>'
          +'<div class="kvs" style="margin-top:4px">'+tags+'</div></span>'+abHtml+'<span class="maya-act">'+act+'</span></div>';
      }).join('');
    }
  }
  const selObj=(MLIST||[]).find(c=>c.path===MSEL);
  const selRunning=!!(s.running&&selObj&&(s.config_path===selObj.path||s.config_id===selObj.id));
  $('#mayastart').disabled=!MSEL||!!s.running;
  $('#mayaswitch').disabled=!MSEL||!s.running||selRunning;
  $('#mayastop').disabled=!s.running;
  $('#mayastop').textContent=s.running&&s.state!=='ready'?'Cancel load':'Stop';
  $('#mayakeybtn').disabled=!s.key_set&&!(selObj&&selObj.key_set);
}
async function loadMaya(){
  try{
    const [cfgs,st]=await Promise.all([api('/api/maya/configs'),api('/api/maya/status')]);
    MLIST=(cfgs&&cfgs.configs)||[];
    MAYA=st;
    drawMaya(st,MLIST);
    drawHeader();drawChatTarget();
  }catch(e){}
}
async function refreshMayaLog(){
  try{
    const d=await api('/api/maya/log');
    if(d.path)$('#mayalogpath').textContent=d.path;
    MAYALOGTEXT=d.log||'';
    paintFilteredLog($('#mayalog'),MAYALOGTEXT,'#mayalogfilter','#mayalogauto','#mayalogn');
  }catch(e){}
}
$('#mayadetail').addEventListener('click',e=>{const b=e.target.closest('[data-copy]');if(b)copy(b.dataset.copy,'Base URL')});
$('#mayaconfigs').addEventListener('change',async e=>{
  const cb=e.target.closest('[data-mablate]');if(!cb)return;
  const row=cb.closest('[data-mpath]'),on=cb.checked;
  cb.disabled=true;
  try{const r=await post('/api/maya/ablate',{config:row.dataset.mpath,on});
    toast('Ablation '+(on?'on':'off')+' for '+row.dataset.mname+' · '+r.note,'ok',r.live?4000:8000);
    MLIST=null;await loadMaya()}
  catch(err){cb.checked=!on;toast('Ablation: '+err.message,'err',9000)}
  finally{cb.disabled=false}
});
$('#mayaconfigs').addEventListener('click',e=>{
  const g=e.target.closest('[data-goto]');if(g)return setTab(g.dataset.goto);
  const b=e.target.closest('[data-mact]');if(!b)return;
  const row=b.closest('[data-mpath]');MSEL=row.dataset.mpath;
  ({start:'#mayastart',switch:'#mayaswitch',stop:'#mayastop'})[b.dataset.mact]&&$(({start:'#mayastart',switch:'#mayaswitch',stop:'#mayastop'})[b.dataset.mact]).click();
});
$('#mayalogref').addEventListener('click',refreshMayaLog);
let MAYALOGTEXT='';
$('#mayalogfilter').addEventListener('input',()=>paintFilteredLog($('#mayalog'),MAYALOGTEXT,'#mayalogfilter','#mayalogauto','#mayalogn'));
$('#mayalogauto').addEventListener('change',()=>{if($('#mayalogauto').checked)$('#mayalog').scrollTop=1e9});
$('#mayalogcopy').addEventListener('click',()=>copy(MAYALOGTEXT,'Maya log'));
$('#mayastart').addEventListener('click',async()=>{
  if(!MSEL)return;
  $('#mayastart').disabled=true;
  try{
    await withConflictRetry(()=>post('/api/maya/start',{config:MSEL,switch:false}));
    toast('Maya starting. Large models take a few minutes; progress shows at the top of this page','ok',6000);
  }catch(e){if(!e.cancelled)toast('Start failed: '+e.message,'err',12000)}
  loadMaya();refreshMayaLog();
});
$('#mayaswitch').addEventListener('click',async()=>{
  if(!MSEL)return;
  const to=(MLIST.find(c=>c.path===MSEL)||{}).model_name||'the selected config';
  if(!await confirmDlg('Switch Maya','Stop <b>'+esc(MAYA&&MAYA.model_name||'the running model')+'</b> and start <b>'+esc(to)+'</b>?','Switch',true))return;
  $('#mayaswitch').disabled=true;
  try{
    await post('/api/maya/switch',{config:MSEL,switch:true});
    toast('Switching Maya. Large models take a few minutes; progress shows at the top of this page','ok',6000);
  }catch(e){toast('Switch failed: '+e.message,'err',12000)}
  loadMaya();refreshMayaLog();
});
$('#mayastop').addEventListener('click',async()=>{
  const loading=MAYA&&MAYA.running&&MAYA.state!=='ready';
  if(!await confirmDlg(loading?'Cancel Maya load':'Stop Maya',(loading?'Stop loading ':'Stop ')+'<b>'+esc(MAYA&&MAYA.model_name||'Maya')+'</b> and release its GPU memory?',loading?'Cancel load':'Stop',true))return;
  USER_STOP_AT=Date.now();
  $('#mayastop').disabled=true;
  try{
    const r=await post('/api/maya/stop');
    toast(r.stopped?'Maya stopped & VRAM released':'Stop requested — check log',r.stopped?'ok':'warn');
  }catch(e){toast('Stop failed: '+e.message,'err')}
  loadMaya();refreshMayaLog();
});
$('#mayakeybtn').addEventListener('click',async()=>{
  try{
    const q=MSEL?('&config='+encodeURIComponent(MSEL)):'';
    const d=await api('/api/maya/key?reveal=1'+q);
    if(!d.key_set||!d.key)return toast('No API key configured','warn');
    await copy(d.key,'Maya API key');
  }catch(e){toast('Failed: '+e.message,'err')}
});

/* ============================== HF pull (resumable) ============================== */
let HFREPO='',DLPREV={},DLTIMER=null;
async function hfSearch(){
  const q=$('#hfq').value.trim();if(!q)return;
  $('#hfinfo').textContent='searching…';
  let res;try{res=await api('/api/hf/search?q='+encodeURIComponent(q))}
  catch(e){$('#hfinfo').textContent='';return toast('Search failed: '+e.message,'err')}
  $('#hfinfo').textContent=res.length+' repos';
  $('#hfresults').innerHTML=res.length?res.map(m=>'<div class="frow" data-repo="'+esc(m.id)+'">'
    +'<span style="flex:1;min-width:0"><b>'+esc(m.id)+'</b><br><span class="hint">downloads '
    +n0(m.downloads)+' · likes '+n0(m.likes)+'</span></span><span class="tag">Inspect files</span></div>').join('')
    :'<div class="empty"><b>No repos found</b>Try a broader search term.</div>';
}
$('#hfsearch').addEventListener('click',hfSearch);
$('#hfq').addEventListener('keydown',e=>{if(e.key==='Enter')hfSearch()});
$('#hfresults').addEventListener('click',e=>{const r=e.target.closest('[data-repo]');if(r)hfFiles(r.dataset.repo)});
async function hfFiles(repo){
  HFREPO=repo;
  let files;try{files=await api('/api/hf/files?repo='+encodeURIComponent(repo))}
  catch(e){return toast('Repo lookup failed: '+e.message,'err')}
  $('#hfrepo').textContent=repo;
  const budgetBytes=((MODELS[0]&&MODELS[0].fit&&MODELS[0].fit.budget_mb)||24000)*1048576;
  $('#hffiles').innerHTML=files.length?files.map(f=>{
    const fits=f.size&&f.size*1.12<=budgetBytes;
    return '<label class="frow"><input type="checkbox" value="'+esc(f.path)+'" data-size="'+(f.size||0)+'">'
      +'<span class="p" title="'+esc(f.path)+'">'+esc(f.path)+'</span>'
      +(f.size?'<span class="tag '+(fits?'ok':'warn')+'">'+(fits?'fits VRAM':'large')+'</span>':'')
      +'<span class="tag mut">'+esc(f.size_h)+'</span></label>';
  }).join(''):'<div class="empty"><b>No GGUF files</b>This repo has no .gguf in its root tree.</div>';
  $('#hffilesbox').classList.remove('hide');
  totsize();
}
function totsize(){
  const s=$$('#hffiles input:checked').reduce((a,i)=>a+(+i.dataset.size||0),0);
  const n=$$('#hffiles input:checked').length;
  $('#hftotal').textContent=n?n+' files · '+gib(s):'nothing selected';
}
$('#hffiles').addEventListener('change',totsize);
$('#hfnone').addEventListener('click',()=>{$$('#hffiles input').forEach(i=>i.checked=false);totsize()});
$('#hfpull').addEventListener('click',async()=>{
  const checked=$$('#hffiles input:checked');
  const sel=checked.map(i=>i.value);
  const sizes={};checked.forEach(i=>{sizes[i.value]=Number(i.dataset.size)||0;});
  if(!sel.length)return toast('Select at least one file','warn');
  try{await post('/api/hf/pull',{repo:HFREPO,files:sel,sizes});
    toast('Queued '+sel.length+' file'+(sel.length>1?'s':''),'ok');ensureDl(true);pollDownloads()}
  catch(e){toast('Pull failed: '+e.message,'err',10000)}
});
function ensureDl(on){
  if(on&&!DLTIMER)DLTIMER=setInterval(()=>{if(!document.hidden)poll('downloads',pollDownloads)},1200);
  if(!on&&DLTIMER){clearInterval(DLTIMER);DLTIMER=null}
}
let DL_DONE_IDS=new Set(),DL_SEEDED=false,DL_ACTIVE=0;
async function pollDownloads(){
  let ds;try{ds=await api('/api/downloads')}catch(e){return}
  if(!DL_SEEDED){DL_SEEDED=true;ds.forEach(d=>{if(d.status==='done')DL_DONE_IDS.add(d.id)});}  // finished before this page load
  const activeCount=ds.filter(d=>d.status==='downloading'||d.status==='queued').length;
  DL_ACTIVE=activeCount;DL_LAST=ds;drawJobs();
  const nb=$('#nb-dl');
  if(nb){nb.textContent=String(activeCount);nb.classList.toggle('hide',activeCount===0);}
  let newlyDone=false;
  ds.forEach(d=>{if(d.status==='done'&&!DL_DONE_IDS.has(d.id)){DL_DONE_IDS.add(d.id);newlyDone=true;}});
  if(newlyDone){loadModels();toast('Download finished · model library updated','ok',3200);}
  if(!ds.length){$('#downloads').innerHTML='<span class="hint">No downloads queued.</span>';$('#dlinfo').textContent='';ensureDl(false);return}
  const live=activeCount>0;
  $('#dlinfo').textContent=ds.length+' job'+(ds.length>1?'s':'')+(live?' · active':'');
  $('#downloads').innerHTML=ds.map(d=>{
    const pct=d.total?Math.round(100*d.done/d.total):0;
    const now=Date.now(),p=DLPREV[d.id]||{d:d.done,t:now};
    const dt=(now-p.t)/1000,spd=dt>0.4?(d.done-p.d)/dt:null;
    if(d.status==='downloading'&&dt>0.4)DLPREV[d.id]={d:d.done,t:now};
    const eta=(spd>0&&d.total&&d.done<d.total)?fmtUp((d.total-d.done)/spd):null;
    const kind=d.status==='done'?'ok':d.status==='error'?'err':(d.status==='paused'||d.status==='cancelled')?'warn':'acc';
    const canResume=d.status==='paused'||d.status==='error'||d.status==='cancelled';
    const dis=DL_BUSY.has(d.id)?' disabled':'';
    return '<div class="dl"><div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">'
      +'<span style="flex:1;min-width:0;font-family:var(--mono);font-size:12px" title="'+esc(d.dest)+'">'+esc(d.file)+'</span>'
      +'<span class="tag '+kind+'">'+esc(d.status)+'</span>'
      +(d.total?'<span class="tag mut">'+pct+'% · '+gib(d.done)+' / '+gib(d.total)+'</span>':'')
      +(d.status==='downloading'&&spd!=null?'<span class="tag mut">'+(spd/1048576).toFixed(1)+' MB/s</span>':'')
      +(d.status==='downloading'&&eta?'<span class="tag mut">ETA '+eta+'</span>':'')
      +(d.status==='downloading'?'<button class="btn xs" data-pause="'+esc(d.id)+'"'+dis+'>Pause</button>':'')
      +(canResume?'<button class="btn xs primary" data-resume="'+esc(d.id)+'"'+dis+'>Resume</button>':'')
      +(d.status!=='done'?'<button class="btn xs danger" data-cancel="'+esc(d.id)+'"'+dis+'>Cancel</button>':'')
      +'</div>'+(d.total?'<div class="meter"><i style="width:'+pct+'%"></i></div>':'')
      +(d.error?'<p class="hint" style="color:var(--err);margin:5px 0 0">'+esc(d.error)+'</p>':'')+'</div>';
  }).join('');
  ensureDl(live);
}
let DL_LAST=[];
const DL_BUSY=new Set();  // ids with a pause/resume/cancel in flight (survives the 1.2 s re-render)
async function dlAction(btn,verb,url,body,after){
  if(DL_BUSY.has(body.id))return;
  DL_BUSY.add(body.id);btn.disabled=true;
  try{await post(url,body);if(after)after();}
  catch(err){toast(verb+' failed: '+err.message,'err');}
  finally{DL_BUSY.delete(body.id);btn.disabled=false;pollDownloads();}
}
$('#downloads').addEventListener('click',async e=>{
  const p=e.target.closest('[data-pause]');
  if(p)return dlAction(p,'Pause','/api/downloads/cancel',{id:p.dataset.pause,delete_part:false});
  const r=e.target.closest('[data-resume]');
  if(r)return dlAction(r,'Resume','/api/downloads/resume',{id:r.dataset.resume},()=>ensureDl(true));
  const c=e.target.closest('[data-cancel]');
  if(c){
    const d=DL_LAST.find(x=>x.id===c.dataset.cancel)||{};
    const part=d.done?gib(d.done):'the';
    if(!await confirmDlg('Cancel download','Cancel <b>'+esc(d.file||'this download')+'</b> and delete '+esc(part)
      +' partial <code>.part</code> file? It cannot be resumed afterwards.<br><br>Use <b>Pause</b> to keep it.','Delete partial',true))return;
    return dlAction(c,'Cancel','/api/downloads/cancel',{id:c.dataset.cancel,delete_part:true});
  }
});

/* ============================== settings ============================== */
/* ============================== engine setup ============================== */
let SETUP=null,SETUPTIMER=null,SETUP_SEEN=null;
async function loadSetup(){
  try{SETUP=await api('/api/setup/status');drawSetup()}catch(e){}
}
/* What is newer than the installed engines. llama.cpp's comes with /api/setup/status. */
let UPD={};
const ENG_LABEL={strata:'Strata',avalon:'Avalon',keyhole:'Keyhole',maya:'Maya'};
async function loadUpdates(force){
  const b=$('#setup-updates');b.disabled=true;b.textContent='Checking…';
  try{UPD=(await api('/api/setup/updates'+(force?'?refresh=1':''))).engines||{};drawSetup()}
  catch(e){if(force)toast('Update check failed: '+e.message,'err')}
  b.disabled=false;b.textContent='Check for updates';
}
function drawUpdates(running){
  for(const e in ENG_LABEL){
    const u=UPD[e];if(!u)continue;
    const c=$('#setup-'+e+'-chip'),b=$('#setup-'+e+'-btn'),tags=[u.installed&&'version '+u.installed,u.update&&'newest '+u.latest,u.note];
    $('#setup-'+e+'-detail').insertAdjacentHTML('beforeend',tags.filter(Boolean).map(x=>'<span class="tag">'+esc(x)+'</span>').join('')
      +(u.blocked||u.error?'<span class="hint">'+esc(u.blocked||'No update check: '+u.error)+'</span>':''));
    if(!u.update)continue;
    c.textContent='update available';c.className='tag warn';
    b.textContent='Update';b.disabled=running||!!u.blocked;
  }
}
function drawSetup(){
  if(!SETUP)return;
  const L=SETUP.llama||{},S=SETUP.strata||{},A=SETUP.avalon||{},K=SETUP.keyhole||{},M=SETUP.maya||{},J=SETUP.job||{};
  const chip=(id,ok,txt)=>{const c=$(id);c.textContent=txt;c.className='tag '+(ok?'ok':'err')};
  chip('#setup-llama-chip',L.installed,L.installed?(L.update_available?'update available':'installed'):'not installed');
  $('#setup-llama-detail').innerHTML=[L.version?('version '+L.version):null,L.binary?('bin '+L.binary):null,
    L.update_available?('latest release '+(L.latest||'')):null,L.platform?('target '+L.platform):null]
    .filter(Boolean).map(x=>'<span class="tag">'+esc(x)+'</span>').join('');
  $('#setup-llama-btn').textContent=L.installed?(L.update_available?'Update to '+(L.latest||'latest'):'Reinstall latest'):'Install latest';
  chip('#setup-strata-chip',S.installed,S.installed?'installed':'not installed');
  $('#setup-strata-detail').innerHTML=S.binary?'<span class="tag">bin '+esc(S.binary)+'</span>':'<span class="hint">official one-line installer</span>';
  $('#setup-strata-btn').textContent=S.installed?'Reinstall':'Install (official installer)';
  chip('#setup-avalon-chip',A.installed,A.installed?'built':(A.source_exists?'source present':'no source'));
  $('#setup-avalon-detail').innerHTML=[A.source?('src '+A.source):null,A.installed?('bin '+A.binary):null]
    .filter(Boolean).map(x=>'<span class="tag">'+esc(x)+'</span>').join('')||'<span class="hint">clone Avalon into ~/avalon first</span>';
  $('#setup-avalon-btn').disabled=!A.source_exists;
  $('#setup-avalon-btn').textContent=A.installed?'Rebuild':'Build from source';
  chip('#setup-keyhole-chip',K.installed,K.installed?(K.draft?'installed':'no draft model'):K.supported?'not installed':'Linux only');
  $('#setup-keyhole-detail').innerHTML=K.binary?'<span class="tag">bin '+esc(K.binary)+'</span>':'<span class="hint">the fastest engine for Qwen4 35B and Muse Glimmer 1.5</span>';
  $('#setup-keyhole-btn').textContent=K.installed?(K.draft?'Installed':'Add the draft model'):'Install';
  const khOff=!K.supported||K.installed&&K.draft;
  chip('#setup-maya-chip',M.installed,M.installed?'installed':'not installed');
  $('#setup-maya-detail').innerHTML=M.installed?'<span class="tag">in '+esc(M.dir)+'</span>':'<span class="hint">Download Project Maya into '+esc(M.dir||'')+' first</span>';
  $('#setup-maya-btn').textContent=M.installed?'Up to date':'Update';
  const jc=$('#setupjobchip');
  jc.textContent=J.state==='running'?(J.name||'job')+'…':J.state;
  jc.className='tag '+(J.state==='running'?'warn':J.state==='failed'?'err':J.state==='done'?'ok':'mut');
  const box=$('#setuplog');
  if(J.log&&J.log.length){box.classList.remove('hide');paintInto(box,J.log.join('\n'))}
  const running=J.state==='running';
  $('#setup-cancel').classList.toggle('hide',!(running&&J.cancellable));
  $$('#t-settings button[id^="setup-"][id$="-btn"]').forEach(b=>b.disabled=running);
  if(!A.source_exists)$('#setup-avalon-btn').disabled=true;
  if(khOff)$('#setup-keyhole-btn').disabled=true;
  $('#setup-maya-btn').disabled=true;
  drawUpdates(running);
  if(running&&!SETUPTIMER)SETUPTIMER=setInterval(()=>{if(!document.hidden)poll('setup',loadSetup);if(tab!=='settings'){clearInterval(SETUPTIMER);SETUPTIMER=null}},1500);
  if(!running&&SETUPTIMER){clearInterval(SETUPTIMER);SETUPTIMER=null}
  // SETUP is replaced on every load, so remember which job outcome was already announced;
  // the first load only records it (a job that finished before this page load is not news).
  const jk=(J.name||'')+':'+(J.started||0)+':'+(J.state||'');
  if(SETUP_SEEN===null)SETUP_SEEN=jk;
  else if(jk!==SETUP_SEEN){
    SETUP_SEEN=jk;
    if(J.state==='done'&&J.name==='Maya setup')engSetupDone();
    else if(J.state==='done'){if(!qsOwns(J.started))toast('Engine setup finished','ok');loadSettings();loadUpdates();loadModels();pollStatus(true);if(tab==='keyhole')loadKeyhole(true)}
    if(J.state==='failed'&&(J.log||[]).slice(-1)[0]==='failed: cancelled')toast('Setup cancelled','ok');
    else if(J.state==='failed')toast('Engine setup failed. See the log in Settings.','err',8000,{actions:[{label:'Open log',run:()=>setTab('settings')}]});
  }
  drawJobs();
}
async function engSetupDone(){
  const w=ENG_SETUP;ENG_SETUP=null;
  await loadEngineModels();
  const x=w&&engOf(w).engines.find(y=>y.engine==='maya'&&y.state==='ready');
  if(x)toast(w.name+' is ready for Maya','ok',0,{sticky:true,actions:[{label:'Load now',run:()=>engLaunch(x,w.name)}]});
  else toast('Maya setup finished. If the model is not startable yet, the setup log says what is missing.','warn',0,{sticky:true,
    actions:[{label:'Open log',run:()=>setTab('settings')},{label:'Open Maya',run:()=>setTab('maya')}]});
}
$('#setup-cancel').addEventListener('click',async()=>{
  if(!await confirmDlg('Cancel setup','Stop the running setup? You can start it again later.','Stop setup',true))return;
  try{await post('/api/setup/cancel');loadSetup()}catch(e){toast('Cancel failed: '+e.message,'err')}
});
async function setupInstall(engine,variant,msg){
  if(!await confirmDlg('Engine setup',msg,'Install',false))return;
  try{await post('/api/setup/install',{engine,variant,confirm:true});toast('Setup started: '+engine,'ok');loadSetup()}
  catch(e){toast('Setup failed: '+e.message,'err',8000)}
}
const UPDATE_SAYS={
  strata:'Strata downloads the new version, loads a model with it as a test, and switches only if that works. No model may be running.',
  avalon:'This gets the newest Avalon and builds it, which can take many minutes. If it does not build, the version you have is put back.',
  keyhole:'The download is about 65 MB. It is used only if Keyhole\'s maker signed it and it accepts your models. The version you have is kept.',
  maya:'This moves Maya to its newest release. The next start compiles what changed first, so it takes several minutes longer.'};
async function engineUpdate(e){
  const u=UPD[e];
  if(!await confirmDlg('Update '+ENG_LABEL[e],'From <b>'+esc(u.installed||'the version you have')+'</b> to <b>'+esc(u.latest)+'</b>.<br><br>'+UPDATE_SAYS[e],'Update',false))return;
  try{await post('/api/setup/update',{engine:e,confirm:true});toast('Updating '+ENG_LABEL[e],'ok');loadSetup()}
  catch(x){toast('Update not started: '+x.message,'err',8000)}
}
$('#setup-updates').addEventListener('click',()=>{loadSetup();loadUpdates(true)});
$('#setup-maya-btn').addEventListener('click',()=>engineUpdate('maya'));
$('#setup-llama-btn').addEventListener('click',()=>{
  const v=$('#setup-llama-variant').value;
  setupInstall('llama',v,'Download the latest official llama.cpp release build for this machine ('+(SETUP&&SETUP.llama.platform||'')+'), unpack it under the panel data dir, and point server_binary at it?');
});
$('#setup-strata-btn').addEventListener('click',()=>{
  if(UPD.strata&&UPD.strata.update)return engineUpdate('strata');
  setupInstall('strata','auto','Run the official Strata installer script on this machine? It downloads the engine for your GPU.');
});
$('#setup-avalon-btn').addEventListener('click',()=>{
  if(UPD.avalon&&UPD.avalon.update)return engineUpdate('avalon');
  setupInstall('avalon','auto','Configure and build llama-server from ~/avalon (cmake, full target)? This can take a while.');
});

$('#setup-keyhole-btn').addEventListener('click',()=>{
  if(UPD.keyhole&&UPD.keyhole.update)return engineUpdate('keyhole');
  setupInstall('keyhole','auto','Download Keyhole (65 MB) and its Qwen4 35B draft model (2 GB) into ~/keyhole? Both are checked against the exact files this panel was tested with. Your own models are not changed.');
});

async function loadSettings(){
  try{
    const s=await api('/api/settings');
    $('#set-dirs').value=(s.model_dirs||[]).join('\n');
    $('#set-bin').value=s.server_binary||'';
    $('#set-ctx').value=s.ctx||16384;
    $('#set-port').value=s.port_base||8081;
    const mLan=!!s.model_server_lan;
    $('#set-modelhost').checked=mLan;
    $('#sethostwrap').classList.toggle('on',mLan);
    $('#set-modelhost-hint').textContent=mLan
      ?('Other devices can connect at '+(s.lan_ip||'127.0.0.1'))
      :'Only this computer can connect';
    $('#set-idle').value=s.idle_unload_min||0;
    $('#set-reserve').value=s.vram_reserve_mb!=null?s.vram_reserve_mb:512;
    $('#set-hftok').value='';
    $('#set-hf-status').textContent=s.hf_token_set?'configured ('+s.hf_token_preview+')':'not set';
    $('#set-stratabin').value=s.strata_bin||'';
    $('#set-strata-status').textContent=s.strata_installed?'found: '+(s.strata_bin_resolved||''):'not found';
    $('#set-strataalias').value=s.strata_alias||'';
    $('#set-stratakey').value='';
    $('#set-stratakey-status').textContent=s.strata_api_key_set?'overridden ('+s.strata_api_key_masked+')':'not set (Strata owns its key)';
    const c=s.caps||{};
    $('#set-caps-badge').textContent=c.exists?'binary verified':'binary missing';
    $('#set-caps-badge').className='tag '+(c.exists?'ok':'err');
    $('#set-bin-ver').textContent=c.version||'';
    const FLAGS={fa_value:'-fa on|off',ncmoe:'--n-cpu-moe',metrics:'--metrics',fit:'--fit',ctk:'-ctk / -ctv',mlock:'--mlock',no_mmap:'--no-mmap',
      parallel:'--parallel',draft:'--model-draft',draft_max:'--draft-max',ot:'-ot',tensor_split:'--tensor-split',tbatch:'--threads-batch',keep:'--keep',jinja:'--jinja'};
    $('#set-bin-flags').innerHTML=c.exists
      ?'<span class="hint">Supported flags:</span>'+Object.keys(FLAGS)
        .map(k=>'<span class="tag '+(c[k]?'ok':'mut')+'" title="'+(c[k]?'Supported by this build':'Not supported by this build')+'">'+esc(FLAGS[k])+(c[k]?' ✓':' –')+'</span>').join('')
      :'<span class="hint">Flag support is checked once the llama-server binary is found (install it under Engine setup above).</span>';
    $('#set-disks').innerHTML=(s.disks||[]).map(d=>d.exists?d.path+': '+d.free_gb+' GB free':d.path+': missing').join(' · ');
    loadPanelProc();
  }catch(e){toast('Failed to load settings: '+e.message,'err')}
}
$('#set-modelhost').addEventListener('change',e=>{
  const on=e.target.checked;
  $('#sethostwrap').classList.toggle('on',on);
  $('#set-modelhost-hint').textContent=on
    ?('Other devices will be able to connect at '+(MODEL_HOST_STATE.ip||'127.0.0.1')+'. Press Save settings to apply.')
    :'Only this computer will be able to connect. Press Save settings to apply.';
});
$('#set-reload').addEventListener('click',loadSettings);
$('#set-agentbrain').addEventListener('click',()=>openSection('agent','ag-brain'));
$('#set-save').addEventListener('click',async()=>{
  const btn=$('#set-save');btn.disabled=true;
  try{
    const dirs=$('#set-dirs').value.split('\n').map(x=>x.trim()).filter(Boolean);
    await post('/api/settings',{
      model_dirs:dirs,
      server_binary:$('#set-bin').value.trim(),
      ctx:Number($('#set-ctx').value)||16384,
      port_base:Number($('#set-port').value)||8081,
      model_server_host:$('#set-modelhost').checked?'0.0.0.0':'127.0.0.1',
      idle_unload_min:Number($('#set-idle').value)||0,
      vram_reserve_mb:Number($('#set-reserve').value)||0,
      hf_token:$('#set-hftok').value.trim(),
      strata_bin:$('#set-stratabin').value.trim(),
      strata_alias:$('#set-strataalias').value.trim(),
      strata_api_key:$('#set-stratakey').value.trim()
    });
    toast('Settings saved','ok');
    await Promise.all([loadSettings(),loadModels(),loadModelHost(),loadAvalonAccess(),loadAvalon(),pollStatus(true),loadAgentProvider(),loadAgentStatus()]);
  }catch(e){toast('Save failed: '+e.message,'err')}
  btn.disabled=false;
});

/* ============================== panel process ============================== */
const panelPing=()=>api('/api/panel/ping');
async function loadPanelProc(){
  try{
    const p=await panelPing();
    $('#panel-proc-chip').textContent='pid '+p.pid;
    $('#panel-proc-chip').className='tag ok';
    $('#panel-proc-detail').textContent='up '+fmtUp(p.uptime_s)+' · port '+p.port+(p.restartable?'':' · restart unavailable');
    $('#panelrestart').disabled=!p.restartable;
  }catch(e){
    $('#panel-proc-chip').textContent='unreachable';
    $('#panel-proc-chip').className='tag err';
  }
}
async function waitForPanelRestart(before){
  // execv keeps the PID, so watch started_at instead; every poll during the swap fails.
  for(let i=0;i<120;i++){
    await new Promise(r=>setTimeout(r,500));
    try{
      const p=await panelPing();
      if(p.ok&&p.started_at!==before){location.reload();return}
    }catch(e){}
  }
  toast('Panel never answered after restart. Check the service log.','err',15000);
}
$('#panelrestart').addEventListener('click',async()=>{
  if(!await confirmDlg('Restart panel','Re-exec the panel process now? Running models are not stopped, and this tab reconnects automatically.','Restart',true))return;
  const btn=$('#panelrestart');
  let before=null;
  try{before=(await panelPing()).started_at}catch(e){}
  btn.disabled=true;btn.textContent='Restarting…';
  try{await post('/api/panel/restart',{delay_ms:600})}
  catch(e){btn.disabled=false;btn.textContent='Restart panel';return toast('Restart failed: '+e.message,'err')}
  toast('Panel restarting…','warn',4000);
  waitForPanelRestart(before);
});

/* ============================== command palette (Ctrl/Cmd+K) ============================== */
let PAL_ITEMS=[],PAL_IDX=0;
function buildPaletteItems(){
  const items=[];
  items.push({label:'Go to Home',sub:'Quick setup and checkup',run:()=>setTab('home')});
  TABS.forEach((t,i)=>items.push({label:'Go to '+(TAB_TITLES[t]||t),sub:tabKey(i)?'Shortcut '+tabKey(i):'',run:()=>setTab(t)}));
  items.push({label:'Run one-click benchmark on active server',sub:'llama.cpp',run:()=>{setTab('server');$('#benchrun').click()}});
  if(ACTIVE&&ACTIVE.running){
    items.push({label:'Stop active llama-server ('+ACTIVE.alias+')',sub:':'+ACTIVE.port,run:()=>$('#srvstop').click()});
  }
  if(AV&&AV.running){
    items.push({label:'Stop Avalon ('+(AV.profile||'running')+')',sub:':'+(AV.port||8086),run:()=>$('#avalonstop').click()});
  }else if(ALIST&&ALIST.some(p=>p.available)){
    items.push({label:'Start Avalon ('+(ASEL||'flagship')+')',sub:'Avalon',run:()=>{setTab('avalon');$('#avalonstart').click()}});
  }
  (AVSNAPS||[]).forEach(s=>{
    items.push({label:'Launch Avalon snapshot: '+s.name,sub:s.profile||'snapshot',run:async()=>{
      try{await withConflictRetry(()=>post('/api/avalon/snapshots/launch',{id:s.id}));toast('Avalon starting: '+s.name,'ok');setTab('avalon');loadAvalon();}
      catch(e){if(!e.cancelled)toast('Launch failed: '+e.message,'err',10000)}
    }});
  });
  if(KH&&KH.running)items.push({label:'Stop Keyhole ('+KH.model+')',sub:':'+KH.port,run:()=>$('#kh-stop').click()});
  if(STRATA&&STRATA.running){
    items.push({label:'Stop Strata ('+(STRATA.model||'model')+')',sub:':'+(STRATA.port||''),run:()=>$('#stratastopbtn').click()});
  }
  if(MAYA&&MAYA.running){
    items.push({label:'Stop Maya ('+(MAYA.alias||MAYA.model_name||'maya')+')',sub:':'+(MAYA.port||''),run:()=>$('#mayastop').click()});
  }
  items.push({label:'Strata launch options…',sub:'Strata',run:()=>{setTab('strata');if($('#strataformcard').classList.contains('hide'))$('#st-toggleform').click()}});
  items.push({label:'Engine setup and updates (llama.cpp / Strata / Avalon / Keyhole / Maya)',sub:'Settings',run:()=>setTab('settings')});
  items.push({label:'Restart the panel process',sub:'Panel',run:()=>{setTab('settings');loadPanelProc();$('#panelrestart').click()}});
  items.push({
    label:MODEL_HOST_STATE.lan?'Switch model servers to 127.0.0.1 (this machine only)':'Host model servers on 0.0.0.0 (LAN)',
    sub:'currently '+(MODEL_HOST_STATE.host||'127.0.0.1'),
    run:()=>toggleModelHost(!MODEL_HOST_STATE.lan)
  });
  items.push({label:'Toggle light / dark theme',sub:'Appearance',run:()=>$('#theme').click()});
  items.push({label:'Rescan model directories',sub:'Models',run:()=>$('#rescan').click()});
  const engItem=(x,name)=>{if(x.state!=='off'&&!engRunning(x))items.push({label:engBtnText(x)+': '+name,sub:x.detail||x.size_h||ENG_NAME[x.engine],run:()=>engLaunch(x,name)})};
  ((ENG&&ENG.extra)||[]).forEach(x=>engItem(x,x.name));
  MODELS.forEach(m=>{
    engOf(m).engines.forEach(x=>engItem(x,m.name));
    if(engOf(m).llama!==false)items.push({
      label:'Load model: '+m.name,
      sub:m.arch+' · '+m.quant+' · '+m.size_h+(m.fit?' · '+(m.fit.live!==undefined&&fitLive(m.fit.vram_used_mb)?fitLiveText(fitLive(m.fit.vram_used_mb)):m.fit.label):''),
      run:async()=>{
        try{await launchWithConflictRetry(launchBody(m),m.name);
          toast('Loading '+m.name+'…','ok');pollStatus(true)}
        catch(e){if(!e.cancelled)toast('Start failed: '+e.message,'err')}
      }
    });
    items.push({
      label:'Tune & Optimize: '+m.name,
      sub:'Open Launch & Config Optimizer',
      run:()=>openLaunchModal(m)
    });
  });
  return items;
}
function renderPalette(){
  const q=($('#pal-q').value||'').trim().toLowerCase();
  const matched=PAL_ITEMS.filter(it=>!q||(it.label+' '+it.sub).toLowerCase().includes(q)).slice(0,24);
  if(PAL_IDX>=matched.length)PAL_IDX=0;
  $('#pal-list').innerHTML=matched.length?matched.map((it,i)=>
    '<button type="button" class="pal-item'+(i===PAL_IDX?' sel':'')+'" data-pi="'+i+'">'
    +'<span class="pi-main">'+esc(it.label)+'</span><span class="pi-sub">'+esc(it.sub)+'</span></button>'
  ).join(''):'<div class="empty">No matching commands or models</div>';
  $('#pal-list')._matched=matched;
  const selEl=$('#pal-list .pal-item.sel');
  if(selEl)selEl.scrollIntoView({block:'nearest'});
}
function openPalette(){
  PAL_ITEMS=buildPaletteItems();PAL_IDX=0;
  $('#pal-q').value='';
  renderPalette();
  $('#cmdpal').showModal();
  $('#pal-q').focus();
}
$('#cmdbtn').addEventListener('click',openPalette);
$('#pal-q').addEventListener('input',()=>{PAL_IDX=0;renderPalette()});
$('#pal-q').addEventListener('keydown',e=>{
  const m=$('#pal-list')._matched||[];
  if(e.key==='ArrowDown'){e.preventDefault();PAL_IDX=(PAL_IDX+1)%Math.max(1,m.length);renderPalette();}
  else if(e.key==='ArrowUp'){e.preventDefault();PAL_IDX=(PAL_IDX-1+Math.max(1,m.length))%Math.max(1,m.length);renderPalette();}
  else if(e.key==='Enter'&&m[PAL_IDX]){e.preventDefault();$('#cmdpal').close();m[PAL_IDX].run();}
});
$('#pal-list').addEventListener('click',e=>{
  const b=e.target.closest('[data-pi]');if(!b)return;
  const m=($('#pal-list')._matched||[])[Number(b.dataset.pi)];
  if(m){$('#cmdpal').close();m.run();}
});

/* ============================== optimization agent & sidebar ============================== */
let AG_LAST_RESULT=null,AG_PROV_PRESETS={},AG_MAYA_CFGS=[];
async function syncAgentModelOptions(){
  const sel=$('#ag-model');if(!sel)return;
  const eng=$('#ag-engine').value;
  if(eng==='llama'){
    sel.innerHTML='<option value="">The running or pinned model</option>'
      +MODELS.map(m=>'<option value="'+esc(m.path)+'">'+esc(m.name)+' ('+esc(m.quant)+(m.moe?' · MoE':'')+')</option>').join('');
  }else if(eng==='avalon'){
    sel.innerHTML='<option value="flagship">flagship</option><option value="prefast">prefast</option><option value="compact">compact</option>';
  }else if(eng==='maya'){
    try{const d=await api('/api/maya/configs');AG_MAYA_CFGS=d.configs||[];}catch(e){}
    sel.innerHTML='<option value="">Best Maya config</option>'
      +AG_MAYA_CFGS.map(c=>'<option value="'+esc(c.id)+'">'+esc(c.model_name)+' ('+esc(c.engine)+(c.quant?' · '+esc(c.quant):'')+(c.mtp?' · MTP':'')+')</option>').join('');
  }else{
    sel.innerHTML='<option value="">Chosen by Strata</option>'
      +MODELS.map(m=>'<option value="'+esc(m.path)+'">'+esc(m.name)+'</option>').join('');
  }
}
$('#ag-engine')?.addEventListener('change',syncAgentModelOptions);

/* Agent LLM Provider (Hermes-style presets + Custom + Always-On Model Polling) */
async function loadAgentProvider(){
  try{
    const d=await api('/api/agent/provider');
    AG_PROV_PRESETS=d.presets||{};
    const sel=$('#ag-prov-select');
    if(sel&&!sel.options.length){
      sel.innerHTML=Object.entries(AG_PROV_PRESETS).map(([k,v])=>'<option value="'+esc(k)+'">'+esc(v.label)+'</option>').join('');
    }
    if(sel)sel.value=d.provider||'custom';
    if($('#ag-prov-url'))$('#ag-prov-url').value=d.url||(AG_PROV_PRESETS[d.provider]?.url||'');
    if($('#ag-prov-model'))$('#ag-prov-model').value=d.model||'';
    if($('#ag-prov-headers'))$('#ag-prov-headers').value=d.headers||'';
    if($('#ag-prov-key'))$('#ag-prov-key').value='';
    if($('#ag-prov-key-status'))$('#ag-prov-key-status').textContent=d.key_set?'saved ('+d.key_masked+')':'not set';
    if($('#ag-prov-fallback'))$('#ag-prov-fallback').checked=d.fallback_local!==false;
    pollAgentProviderModels(true);
  }catch(e){}
}
async function pollAgentProviderModels(silent){
  const chip=$('#ag-prov-models-chip'),msg=$('#ag-prov-msg');
  if(chip)chip.textContent='polling models…';
  try{
    const prov=$('#ag-prov-select')?.value||'custom';
    const url=($('#ag-prov-url')?.value||'').trim();
    const api_key=($('#ag-prov-key')?.value||'').trim();
    const r=await post('/api/agent/provider/models',{provider:prov,url,api_key});
    const list=r.models||[];
    if(chip){chip.textContent='models: '+list.length;chip.className='tag '+(list.length?'ok':'mut');}
    const dl=$('#ag-prov-models-dl'),pk=$('#ag-prov-model-pick');
    if(dl)dl.innerHTML=list.map(m=>'<option value="'+esc(m)+'"></option>').join('');
    if(pk){
      const cur=$('#ag-prov-model')?.value||'';
      pk.innerHTML='<option value="">— '+(list.length?list.length+' polled models':'no models polled')+' —</option>'
        +list.map(m=>'<option value="'+esc(m)+'"'+(m===cur?' selected':'')+'>'+esc(m)+'</option>').join('');
    }
    if(msg)msg.textContent=r.error?r.error:(list.length?'Polled '+list.length+' model(s) from '+r.url:'');
  }catch(e){
    if(chip){chip.textContent='models: err';chip.className='tag warn';}
    if(!silent)toast('Model poll failed: '+e.message,'warn');
  }
}
$('#ag-prov-select')?.addEventListener('change',()=>{
  const p=AG_PROV_PRESETS[$('#ag-prov-select').value];
  if(p&&typeof p.url==='string')$('#ag-prov-url').value=p.url;
  pollAgentProviderModels(true);
});
$('#ag-prov-url')?.addEventListener('blur',()=>pollAgentProviderModels(true));
$('#ag-prov-key')?.addEventListener('blur',()=>pollAgentProviderModels(true));
$('#ag-prov-model-pick')?.addEventListener('change',()=>{
  const v=$('#ag-prov-model-pick').value;if(v)$('#ag-prov-model').value=v;
});
$('#ag-prov-poll')?.addEventListener('click',()=>pollAgentProviderModels(false));
$('#ag-prov-save')?.addEventListener('click',async()=>{
  const btn=$('#ag-prov-save');btn.disabled=true;
  try{
    const prov=$('#ag-prov-select').value;
    const url=$('#ag-prov-url').value.trim();
    const model=$('#ag-prov-model').value.trim();
    const fallback=$('#ag-prov-fallback').checked;
    const res=await post('/api/agent/provider',{
      provider:prov,
      url:url,
      model:model,
      api_key:$('#ag-prov-key').value.trim(),
      headers:$('#ag-prov-headers').value.trim(),
      fallback_local:fallback
    });
    if(res.status)renderAgentLlmChip(res.status);
    if(prov!=='local_fallback'&&!model){
      toast('Saved, but Model ID is empty — pick or enter a model to enable LLM mode','warn',8000);
    }else{
      toast('Agent LLM provider saved','ok');
    }
    await Promise.all([loadAgentProvider(),loadAgentStatus()]);
  }catch(e){toast('Save provider failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-prov-test')?.addEventListener('click',async()=>{
  const btn=$('#ag-prov-test');btn.disabled=true;
  try{
    const r=await post('/api/agent/provider/test',{});
    if(r.ok){toast('Provider OK ('+r.latency_ms+'ms): '+r.reply,'ok');if($('#ag-prov-msg'))$('#ag-prov-msg').textContent='Connected ('+r.latency_ms+' ms): '+r.reply;}
    else{toast('Provider test failed: '+(r.error||'check config'),'err');if($('#ag-prov-msg'))$('#ag-prov-msg').textContent=r.error||'Test failed';}
  }catch(e){toast('Test failed: '+e.message,'err')}
  btn.disabled=false;
});

function buildAgentPayload(){
  const eng=$('#ag-engine').value;
  const constraints={};
  const mc=Number($('#ag-minctx').value)||0;if(mc>0)constraints.min_ctx=mc;
  const hr=Number($('#ag-headroom').value)||0;if(hr>0)constraints.vram_headroom_mb=hr;
  return {
    engine:eng,
    goal:$('#ag-goal').value,
    model:eng==='avalon'?'':$('#ag-model').value,
    profile:eng==='avalon'?($('#ag-model').value||'flagship'):'flagship',
    constraints,
    user_prompt:$('#ag-prompt').value.trim(),
    max_trials:Number($('#ag-trials').value)||5,
    max_seconds:Number($('#ag-trials').value)>5?900:600
  };
}

/* The one way settings and results are shown: a verdict, then what each setting means. */
const TONE={ok:'ok',warn:'warn',err:'err'};
function settingsHtml(list){
  return list&&list.length?'<dl class="plain">'+list.map(x=>'<dt>'+esc(x.label)+'</dt><dd><b>'+esc(x.value)+'</b><span class="hint">'+esc(x.why)+'</span></dd>').join('')+'</dl>':'';
}
function plainAdviceHtml(p){
  return p?'<p class="verdict '+(TONE[p.tone]||'')+'">'+esc(p.verdict)+'.</p>'+settingsHtml(p.settings):'';
}
const techHtml=notes=>notes&&notes.length?'<details class="more"><summary>Technical details</summary><ul>'+notes.map(n=>'<li>'+esc(n)+'</li>').join('')+'</ul></details>':'';
const titled=(t,html)=>html?'<h3>'+t+'</h3>'+html:'';
function tuneReportHtml(rep){
  const li=a=>a.length?'<ul>'+a.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>':'';
  return '<p class="verdict '+({improved:'ok',tuned:'ok',already_best:'ok',failed:'err'}[rep.verdict]||'')+'">'+esc(rep.sentence)+'</p>'
    +titled('What you get',li(rep.gains))
    +(rep.changes.length?titled('What changed','<dl class="plain">'+rep.changes.map(c=>'<dt>'+esc(c.label)+'</dt><dd><s>'+esc(c.from)+'</s> → <b>'+esc(c.to)+'</b><span class="hint">'+esc(c.why)+'</span></dd>').join('')+'</dl>')
      :titled('Your settings now',settingsHtml(rep.settings)))
    +(rep.tried.length?titled('What was tested','<table class="tried"><tbody>'+rep.tried.map(t=>'<tr'+(t.winner?' class="win"':'')+'><td>'+esc(t.name)+'<span class="hint">'+esc(t.what)+'</span></td><td>'+esc(t.result)+'</td></tr>').join('')+'</tbody></table>'):'')
    +titled('Next',li(rep.next));
}
function renderAgentResult(title,data){
  AG_LAST_RESULT=data;
  $('#ag-result-card').classList.remove('hide');
  $('#ag-result-title').textContent=title;
  const p=data.plain||{};
  $('#ag-result-plain').innerHTML=data.pattern_id!==undefined
    ?'<p class="verdict '+(data.pattern_id==='unknown'?'':'err')+'"><b>'+esc(p.what)+'.</b> '+esc(p.todo)+'.</p>'+titled('Settings with the fix',settingsHtml(data.fix_settings))
    :plainAdviceHtml(p);
  const moe=data.moe;
  $('#ag-result-moe').innerHTML=moe
    ?('<span class="tag '+(moe.feasible?'ok':'err')+'">'+(moe.is_moe?'MoE · '+esc(moe.strategy):esc(moe.strategy))+'</span>'
      +(moe.gpu_hot_path_mb?'<span class="tag mut">GPU hot: '+moe.gpu_hot_path_mb+' MB</span>':'')
      +(moe.cpu_cold_experts_mb?'<span class="tag mut">CPU experts: '+moe.cpu_cold_experts_mb+' MB</span>':'')
      +(data.fit?'<span class="tag '+(data.fit.status==='fit'?'ok':data.fit.status==='tight'?'warn':'err')+'">'+esc(data.fit.badge)+' ('+data.fit.pct+'%)</span>':''))
    :'';
  const extra=data.llm_analysis||data.llm_diagnosis||'';
  if(extra)$('#ag-result-plain').insertAdjacentHTML('beforeend',titled('From the connected AI model','<div class="hint">'+md(extra)+'</div>'));
  $('#ag-result-notes').innerHTML=(data.cause?'<div><b>'+esc(data.title||'')+'</b>: '+esc(data.cause)+'</div>':'')
    +(data.notes||data.remediation_steps||[]).map(n=>'<div>• '+esc(n)+'</div>').join('');
  const cfg=data.config||data.fix_config;
  $('#ag-result-cfg').textContent=cfg?JSON.stringify(cfg,null,2):'No settings to change.';
  $('#ag-apply-btn').textContent=data.fix_config?'Apply the fix and restart':'Use these settings';
  $('#ag-apply-btn').classList.toggle('hide',!cfg);
  $('#ag-save-preset-btn').classList.toggle('hide',!cfg);
  $('#ag-result-card').scrollIntoView({block:'nearest',behavior:'smooth'});
}

function renderAgentLlmChip(lm){
  lm=lm||{};
  const bad=lm.mode==='external'&&lm.last_error;
  const ltxt=lm.mode==='external'?lm.model+(bad?' · unreachable':''):(lm.mode==='local_fallback'?'uses your model':'built-in rules');
  const tip=lm.mode==='external'?('Agent LLM: '+lm.model+' at '+(lm.url||'')+(bad?'\nLast call failed: '+lm.last_error:'')+'\nChange it under Optimizer › Agent brain')
    :lm.mode==='local_fallback'?'Agent LLM: the model this panel is serving':'No LLM configured: answers come from built-in rules and docs';
  for(const id of ['#ag-llm-chip','#ag-sb-llm']){const el=$(id);if(!el)continue;
    el.textContent=ltxt;el.title=tip;el.className='tag ag-llmtag '+(bad?'warn':lm.available?'ok':'mut');}
}

async function loadAgentStatus(){
  try{
    const d=await api('/api/agent/status');
    renderAgentLlmChip(d.llm);
    renderTuneStatus(d.tune);
  }catch(e){}
}

let TUNE_SEEN=null;
function renderTuneStatus(t){
  TUNE_ST=t||null;drawJobs();
  const running=!!(t&&t.running),s=t&&t.session,rep=s&&s.report;
  $('#ag-tune-chip').textContent=running?'testing…':'idle';$('#ag-tune-chip').className='tag '+(running?'acc':'mut');
  const sig=s?s.id+':'+s.state:'';
  if(TUNE_SEEN&&TUNE_SEEN!==sig&&TUNE_SEEN.endsWith(':running')&&rep){   // finished while this page was open
    if(!qsOwns(s.started_ts))toast(rep.headline,rep.verdict==='failed'?'err':'ok',12000,{actions:[{label:'See the result',run:()=>openSection('agent','ag-tune-card')}]});
    loadAgentCheckpoints();loadAgentMemory();pollStatus(true);if(tab==='home')loadHome();
  }
  TUNE_SEEN=sig;
  $('#ag-tune-card').classList.toggle('hide',!s);
  if(!s)return;
  $('#ag-tune-title').textContent=running?'Auto-tune is running':rep.headline;
  $('#ag-tune-state').textContent=running?s.completed_trials+' of '+s.max_trials+' tested':({done:'finished',cancelled:'stopped',failed:'nothing changed'}[s.state]||s.state);
  $('#ag-tune-state').className='tag '+(running?'acc':s.state==='done'?'ok':'mut');
  $('#ag-tune-meter').classList.toggle('hide',!running);
  $('#ag-tune-meter i').style.width=Math.round(100*s.completed_trials/Math.max(1,s.max_trials))+'%';
  $('#ag-tune-stop').classList.toggle('hide',!running);
  $('#ag-tune-rollback').classList.toggle('hide',running||!rep.undo_checkpoint);
  const html=running?'<p class="verdict">'+esc(s.progress)+'</p><p class="hint">The model restarts for each test, so it can\'t be used until this is done. You can leave this page.</p>':tuneReportHtml(rep);
  const box=$('#ag-tune-report');if(box._h!==html){box._h=html;box.innerHTML=html}
  $('#ag-tune-trials').innerHTML=(s.trials||[]).map(tr=>{const m=tr.metrics||tr;return '<div class="kvs" style="margin-bottom:4px">'
    +'<span class="tag '+(tr.ok?'ok':'err')+'">'+esc(tr.label)+'</span>'
    +(tr.ok?'<span class="tag acc">'+esc(m.tok_s)+' tok/s</span><span class="tag mut">TTFT '+esc(m.ttft_ms)+' ms</span>'+(m.vram_mb?'<span class="tag mut">VRAM '+n0(m.vram_mb)+' MB</span>':'')+(tr.score!=null?'<span class="tag mut">score '+esc(tr.score)+'</span>':'')
      :'<span class="hint">'+esc(tr.error||'failed')+'</span>')+'</div>'}).join('');
  $('#ag-tune-log').textContent=(s.log||[]).join('\n');
}

async function loadAgentCheckpoints(){
  try{
    const d=await api('/api/agent/checkpoints');
    const cps=d.checkpoints||[];
    $('#ag-checkpoints').innerHTML=cps.length?cps.map(c=>
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid var(--bd)">'
      +'<div><div style="font-weight:600;font-size:12.5px">'+esc(c.label)+'</div><div class="hint" title="'+esc(c.id)+'">'+esc(engName(c.engine))+' · '+new Date(c.ts*1000).toLocaleString()+'</div></div>'
      +'<div style="display:flex;gap:4px">'
      +'<button class="btn xs" data-cp-restore="'+esc(c.id)+'" data-cp-engine="'+esc(c.engine)+'">Go back to this</button>'
      +'<button class="btn xs danger" data-cp-del="'+esc(c.id)+'" aria-label="Delete checkpoint">×</button>'
      +'</div></div>'
    ).join(''):'<span class="hint">None yet. One is made before every change.</span>';
  }catch(e){}
}

async function loadAgentPresets(){
  try{
    const d=await api('/api/agent/presets');
    const ps=d.presets||[];
    $('#ag-presets').innerHTML=ps.length?ps.map(p=>
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid var(--bd)">'
      +'<div><div style="font-weight:600;font-size:12.5px">'+esc(p.name)+' <span class="tag mut">'+esc(p.engine)+'</span></div>'
      +'<div class="hint">'+esc(p.notes||p.goal)+'</div></div>'
      +'<div style="display:flex;gap:4px">'
      +'<button class="btn xs primary" data-pre-apply="'+esc(p.id)+'">Apply</button>'
      +(p.builtin?'':'<button class="btn xs danger" data-pre-del="'+esc(p.id)+'" aria-label="Delete preset">×</button>')
      +'</div></div>'
    ).join(''):'<span class="hint">No presets.</span>';
    $('#ag-presets')._items=ps;
  }catch(e){}
}

async function loadAgentMemory(){
  try{
    const m=await api('/api/agent/memory');
    const cal=m.vram_calibration||{};
    const best=m.best||[];
    $('#ag-memory').innerHTML=
      '<div class="kvs" style="margin-bottom:8px">'
      +'<span class="tag mut">Tests run: '+m.trial_count+'</span>'
      +'<span class="tag ok">Best settings known: '+m.best_count+'</span>'
      +'<span class="tag mut">Failures remembered: '+m.failure_count+'</span>'
      +'<span class="tag acc">Memory measurements: '+(cal.total_samples||0)+'</span>'
      +'</div>'
      +(best.length?best.slice(0,8).map(b=>
        '<div class="hint" style="padding:3px 0">• <b>'+esc(b.model_key)+'</b> on '+esc(engName(b.engine))+', '+esc(goalName(b.goal).toLowerCase())+': '
        +((b.metrics&&b.metrics.tok_s)?b.metrics.tok_s+' tokens per second'+(b.metrics.vram_mb?', '+gbs(b.metrics.vram_mb)+' of memory':''):'recorded')+'</div>'
      ).join(''):'<span class="hint">Nothing yet. Auto-tune a model and the results are kept here.</span>');
  }catch(e){}
}

async function loadAgentAll(){
  syncAgentModelOptions();
  const sm=$('#ag-spec-model');
  if(sm)sm.innerHTML='<option value="">The running or pinned model</option>'+MODELS.map(m=>'<option value="'+esc(m.path)+'">'+esc(m.name)+'</option>').join('');
  await Promise.all([loadAgentStatus(),loadAgentProvider(),loadAgentCheckpoints(),loadAgentPresets(),loadAgentMemory(),loadThermalGuard()]);
}

/* Phase 2 UI: Thermal Guard */
async function loadThermalGuard(){
  try{
    const d=await api('/api/agent/thermal');
    const c=d.config||{};
    if($('#tg-warn'))$('#tg-warn').value=c.warn_temp_c||80;
    if($('#tg-throttle'))$('#tg-throttle').value=c.throttle_temp_c||88;
    if($('#tg-kill'))$('#tg-kill').value=c.kill_temp_c||95;
    if($('#tg-cool'))$('#tg-cool').value=c.cool_temp_c||70;
    if($('#tg-pwrpct'))$('#tg-pwrpct').value=c.power_throttle_pct||15;
    if($('#tg-vrampct'))$('#tg-vrampct').value=c.vram_pressure_pct||92;
    if($('#tg-enabled'))$('#tg-enabled').checked=!!c.enabled;
    if($('#tg-autoact'))$('#tg-autoact').checked=!!c.auto_act;
    const ch=$('#tg-state-chip');
    if(ch){
      ch.textContent=d.state+(d.hw_override_active?' · hw override':'');
      ch.className='tag '+(d.level===0?'ok':d.level===1?'warn':'err');
    }
    const hc=d.hw_caps||{};
    if($('#tg-hw-hint')&&hc.setup_hint){
      $('#tg-hw-hint').textContent=(hc.vendor&&hc.vendor!=='none'
        ?'GPU: '+hc.vendor+' · fan control '+(hc.fan_writable?'available':'unavailable')+' · power limit '+(hc.power_writable?'available':'unavailable')+'. '
        :'')+(hc.setup_hint||'');
    }
    const evs=d.events||[];
    if($('#tg-events')){
      $('#tg-events').innerHTML=evs.length?evs.slice(0,6).map(e=>'<div>• ['+new Date(e.ts*1000).toLocaleTimeString()+'] <b>'+esc(e.action)+'</b>: '+esc(e.detail)+'</div>').join(''):'No thermal events recorded.';
    }
  }catch(e){}
}
$('#tg-save')?.addEventListener('click',async()=>{
  try{
    await post('/api/agent/thermal/config',{
      enabled:$('#tg-enabled').checked,auto_act:$('#tg-autoact').checked,
      warn_temp_c:Number($('#tg-warn').value),throttle_temp_c:Number($('#tg-throttle').value),
      kill_temp_c:Number($('#tg-kill').value),cool_temp_c:Number($('#tg-cool').value),
      power_throttle_pct:Number($('#tg-pwrpct').value),vram_pressure_pct:Number($('#tg-vrampct').value)
    });
    toast('Thermal guard policy saved','ok');loadThermalGuard();
  }catch(e){toast('Save failed: '+e.message,'err')}
});
$('#tg-eval-now')?.addEventListener('click',async()=>{
  try{const r=await post('/api/agent/thermal/evaluate',{});toast('Thermal eval: '+r.state+' ('+(r.eff_temp_c||0)+'°C)','ok');loadThermalGuard();}
  catch(e){toast('Eval failed: '+e.message,'err')}
});
$$('[data-tg-act]').forEach(b=>b.addEventListener('click',async()=>{
  try{const r=await post('/api/agent/thermal/action',{action:b.dataset.tgAct});toast(r.ok?(r.detail||'Action executed'):(r.error||'Action failed'),r.ok?'ok':'warn');loadThermalGuard();}
  catch(e){toast('Action failed: '+e.message,'err')}
}));

/* Phase 2 UI: Workload Router */
async function runWorkloadRoute(apply){
  const out=$('#ag-route-out');
  try{
    if(apply){
      // Preview first so the confirm can name the engine that is about to restart.
      const pv=await post('/api/agent/route',{task:$('#ag-route-task').value,apply:false,sync_agents:false});
      const eng=pv&&pv.selected&&pv.selected.engine;
      if(!await confirmRelaunch('Launch '+((pv&&pv.selected&&pv.selected.model_key)||'the selected model'),eng))return;
    }
    const r=await post('/api/agent/route',{task:$('#ag-route-task').value,apply,sync_agents:$('#ag-route-sync').checked});
    const s=r.selected;
    out.innerHTML='<div><b>Best match: '+esc(s.model_key)+'</b> on '+esc(engName(s.engine))+'</div>'
      +'<div class="hint" style="margin-bottom:8px">'+(s.reasons||[]).map(esc).join(' · ')+'</div>'+plainAdviceHtml((r.advice||{}).plain)
      +(r.applied?'<div class="tag ok" style="margin-top:6px">Starting now</div>':'')
      +(r.synced_agents?'<div class="tag acc" style="margin-top:6px">Coding tools connected</div>':'');
    if(apply){loadAgentCheckpoints();pollStatus(true);}
  }catch(e){toast('Route failed: '+e.message,'err')}
}
$('#ag-route-preview')?.addEventListener('click',()=>runWorkloadRoute(false));
$('#ag-route-apply')?.addEventListener('click',()=>runWorkloadRoute(true));

/* Phase 2 UI: Speculative Decoding Tuner */
$('#ag-spec-run')?.addEventListener('click',async()=>{
  const btn=$('#ag-spec-run');
  const nDraft=MODELS.filter(m=>/mtp|draft/i.test(m.name)&&!/mmproj/i.test(m.name)).length;
  if(!await confirmDlg('Auto-pair speculative decoding','This relaunches the llama.cpp server about '+(nDraft+1)
    +' times (a baseline plus one run per candidate draft model), benchmarks each, and applies the fastest.<br><br>'
    +'Requests on the current server are interrupted while it runs. Keep this tab open.','Start tuning',true))return;
  const old=btn.textContent;btn.disabled=true;btn.textContent='Tuning... (do not close)';
  try{
    const r=await post('/api/agent/speculate',{model:$('#ag-spec-model').value,apply_best:true});
    $('#ag-spec-out').innerHTML='<div><b>'+esc(r.verdict)+'</b></div>'
      +(r.trials||[]).map(t=>'<div class="hint">• '+esc(t.label)+': '+(t.ok?t.tok_s+' tok/s ('+(t.speedup_pct>=0?'+':'')+t.speedup_pct+'%)':esc(t.error))+'</div>').join('');
    loadAgentCheckpoints();loadAgentMemory();
  }catch(e){toast('Speculation tuner failed: '+e.message,'err')}
  btn.disabled=false;btn.textContent=old;
});

/* Phase 2 UI: HF Recommender */
$('#ag-hf-go')?.addEventListener('click',async()=>{
  const q=($('#ag-hf-q').value||'').trim();if(!q)return;
  const btn=$('#ag-hf-go');btn.disabled=true;
  try{
    const r=await post('/api/agent/hf/recommend',{query:q,goal:$('#ag-hf-goal').value});
    const recs=r.recommendations||[];
    $('#ag-hf-out').innerHTML=recs.length?recs.map((x,i)=>
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:7px 0;border-bottom:1px solid var(--bd)">'
      +'<div><div style="font-weight:600;font-size:12.5px">'+esc(x.repo)+' · <span class="tag acc">'+esc(x.quant)+'</span> <span class="tag '+(x.is_moe?'warn':'ok')+'">'+esc(x.fit_label)+'</span></div>'
      +'<div class="hint">'+x.size_gb+' GB download · needs '+gbs(x.gpu_est_mb)+' of graphics memory'+(x.ram_est_mb?' and '+gbs(x.ram_est_mb)+' of normal memory':'')+(x.mmproj?' · can look at images':'')+(x.draft?' · with word-guessing helper':'')+'</div></div>'
      +'<button class="btn xs primary" data-hf-rec-pull="'+i+'">Download</button></div>'
    ).join(''):'<span class="hint">No fitting GGUF quants found for that query.</span>';
    $('#ag-hf-out')._recs=recs;
  }catch(e){toast('Hugging Face recommendation failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-hf-out')?.addEventListener('click',async e=>{
  const b=e.target.closest('[data-hf-rec-pull]');if(!b)return;
  const rec=($('#ag-hf-out')._recs||[])[Number(b.dataset.hfRecPull)];if(!rec)return;
  try{await post('/api/hf/pull',{repo:rec.repo,files:rec.pull_files});toast('Queued '+rec.pull_files.length+' file(s) from '+rec.repo,'ok');pollDownloads();}
  catch(err){toast('Pull failed: '+err.message,'err')}
});

$('#ag-advise')?.addEventListener('click',async()=>{
  const btn=$('#ag-advise');btn.disabled=true;
  try{
    const d=await post('/api/agent/advise',buildAgentPayload());
    renderAgentResult(d.plain.headline,d);
  }catch(e){toast('Could not recommend settings: '+e.message,'err')}
  btn.disabled=false;
});
async function startTune(payload){
  if(!await confirmDlg('Auto-tune','This starts <b>'+esc(engName(payload.engine))+'</b> several times with different settings, measures each and keeps the best.<br><br>'
    +'It takes a few minutes, longer for big models. The model can\'t be used meanwhile. Your current settings are saved first.','Start',false))return;
  const d=await post('/api/agent/tune/start',payload);
  TUNE_SEEN=null;renderTuneStatus(d);loadAgentCheckpoints();openSection('agent','ag-tune-card');
}
$('#ag-effort').addEventListener('change',e=>{$('#ag-trials').value=e.target.value});
$('#ag-tune-start')?.addEventListener('click',async()=>{
  const btn=$('#ag-tune-start');btn.disabled=true;
  try{await startTune(buildAgentPayload())}catch(e){toast('Auto-tune could not start: '+e.message,'err')}
  btn.disabled=false;
});
const ENGINE_LABEL={llama:'llama.cpp',avalon:'Avalon',keyhole:'Keyhole',strata:'Strata',maya:'Maya'};
const goalName=g=>{const o=[...$('#ag-goal').options].find(x=>x.value===g);return o?o.textContent:String(g||'custom')};
const engName=e=>ENGINE_LABEL[e]||e||'the engine';
const confirmRelaunch=(what,eng)=>confirmDlg(what,esc(what)+'?<br><br>This restarts <b>'+esc(engName(eng))
  +'</b>; requests in flight are interrupted.','Continue',true);
$('#ag-tune-stop')?.addEventListener('click',async()=>{
  try{await post('/api/agent/tune/stop',{rollback:true});toast('Stopping, then putting your settings back…','ok')}
  catch(e){toast('Stop failed: '+e.message,'err')}
  loadAgentStatus();
});
$('#ag-tune-rollback')?.addEventListener('click',async()=>{
  const eng=TUNE_ST&&TUNE_ST.session&&TUNE_ST.session.engine;
  if(!await confirmRelaunch('Go back to the settings from before the auto-tune',eng))return;
  try{await post('/api/agent/tune/stop',{rollback:true});toast('Your earlier settings are back','ok')}
  catch(e){toast('Rollback failed: '+e.message,'err')}
  loadAgentStatus();
});
$('#ag-diagnose')?.addEventListener('click',async()=>{
  const btn=$('#ag-diagnose');btn.disabled=true;
  try{
    const d=await post('/api/agent/diagnose',{engine:$('#ag-engine').value});
    renderAgentResult('What went wrong with '+engName(d.engine),d);
  }catch(e){toast('Diagnose failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-cp-now')?.addEventListener('click',async()=>{
  try{
    const cp=await post('/api/agent/checkpoints',{engine:$('#ag-engine').value,label:'Manual checkpoint ('+$('#ag-engine').value+')'});
    toast('Saved. Find it under Undo and saved settings','ok');loadAgentCheckpoints();
  }catch(e){toast('Checkpoint failed: '+e.message,'err')}
});
$('#ag-apply-btn')?.addEventListener('click',async()=>{
  if(!AG_LAST_RESULT)return;
  const cfg=AG_LAST_RESULT.config||AG_LAST_RESULT.fix_config;if(!cfg)return;
  if(!await confirmRelaunch('Checkpoint, apply and launch this config',AG_LAST_RESULT.engine))return;
  const btn=$('#ag-apply-btn');btn.disabled=true;
  try{
    const r=await post('/api/agent/apply',{engine:AG_LAST_RESULT.engine,config:cfg,launch:true,goal:AG_LAST_RESULT.goal||'balanced'});
    toast('Applied & launched (checkpoint '+r.checkpoint_id+')','ok');
    loadAgentCheckpoints();pollStatus(true);
  }catch(e){toast('Apply failed: '+e.message,'err')}
  btn.disabled=false;
});
$('#ag-save-preset-btn')?.addEventListener('click',async()=>{
  if(!AG_LAST_RESULT)return;
  const cfg=AG_LAST_RESULT.config||AG_LAST_RESULT.fix_config;if(!cfg)return;
  const nm=prompt('Preset name:',(AG_LAST_RESULT.engine||'llama')+' · '+(AG_LAST_RESULT.goal||'custom'));
  if(!nm)return;
  try{
    await post('/api/agent/presets',{name:nm,engine:AG_LAST_RESULT.engine,goal:AG_LAST_RESULT.goal||'balanced',config:cfg,notes:(AG_LAST_RESULT.notes||[])[0]||''});
    toast('Preset saved','ok');loadAgentPresets();
  }catch(e){toast('Save preset failed: '+e.message,'err')}
});
$('#ag-cp-refresh')?.addEventListener('click',loadAgentCheckpoints);
$('#ag-pre-refresh')?.addEventListener('click',loadAgentPresets);
$('#ag-mem-refresh')?.addEventListener('click',loadAgentMemory);
$('#ag-mem-clear')?.addEventListener('click',async()=>{
  if(!await confirmDlg('Clear agent memory','Delete every recorded trial, winner and VRAM calibration sample? The agent falls back to estimates until it learns again.','Clear memory',true))return;
  try{await api('/api/agent/memory',{method:'DELETE'});toast('Agent memory cleared','ok')}
  catch(e){toast('Clear failed: '+e.message,'err')}
  loadAgentMemory();
});
$('#ag-checkpoints')?.addEventListener('click',async e=>{
  const r=e.target.closest('[data-cp-restore]');
  if(r){
    if(!await confirmRelaunch('Restore checkpoint '+r.dataset.cpRestore,r.dataset.cpEngine))return;
    r.disabled=true;
    try{await post('/api/agent/checkpoints/'+r.dataset.cpRestore+'/restore',{relaunch:true});toast('Checkpoint restored','ok');pollStatus(true);}
    catch(err){toast('Restore failed: '+err.message,'err')}
    r.disabled=false;
    return;
  }
  const d=e.target.closest('[data-cp-del]');
  if(d){
    if(!await confirmDlg('Delete checkpoint','Delete checkpoint <b>'+esc(d.dataset.cpDel)+'</b>? You will not be able to roll back to it.','Delete',true))return;
    try{await api('/api/agent/checkpoints/'+encodeURIComponent(d.dataset.cpDel),{method:'DELETE'});toast('Checkpoint deleted','ok')}
    catch(err){toast('Delete failed: '+err.message,'err')}
    loadAgentCheckpoints();
  }
});
$('#ag-presets')?.addEventListener('click',async e=>{
  const a=e.target.closest('[data-pre-apply]');
  if(a){
    const p=($('#ag-presets')._items||[]).find(x=>x.id===a.dataset.preApply);
    if(!p)return;
    if(!await confirmRelaunch('Apply preset '+p.name,p.engine))return;
    try{const r=await post('/api/agent/apply',{engine:p.engine,config:p.config,launch:true,goal:p.goal||'balanced'});toast('Applied preset '+p.name+' (checkpoint '+r.checkpoint_id+')','ok');loadAgentCheckpoints();pollStatus(true);}
    catch(err){toast('Apply preset failed: '+err.message,'err')}
    return;
  }
  const d=e.target.closest('[data-pre-del]');
  if(d){
    const p=($('#ag-presets')._items||[]).find(x=>x.id===d.dataset.preDel);
    if(!await confirmDlg('Delete preset','Delete preset <b>'+esc(p?p.name:d.dataset.preDel)+'</b>?','Delete',true))return;
    try{await api('/api/agent/presets/'+encodeURIComponent(d.dataset.preDel),{method:'DELETE'});toast('Preset deleted','ok')}
    catch(err){toast('Delete failed: '+err.message,'err')}
    loadAgentPresets();
  }
});

/* Quick triggers on llama.cpp / Strata / Avalon tabs */
document.addEventListener('click',e=>{
  const q=e.target.closest('[data-agent-quick]');if(!q)return;
  const [eng,act]=q.dataset.agentQuick.split(':');
  setTab('agent');
  if($('#ag-engine')){$('#ag-engine').value=eng;syncAgentModelOptions();}
  if(act==='diagnose')$('#ag-diagnose')?.click();
  else $('#ag-tune-start')?.click();
});

/* Collapsible Agent Chat Sidebar + Comprehensive Clickable Action Menu */
let AG_ACTIONS=[];
let AG_ACTIVE_TPL=null;

function currentAgentEngine(){
  return (tab==='strata'||tab==='avalon'||tab==='maya')?tab:($('#ag-engine')?.value||'llama');
}
/* The model picked in the Agent panel, sent with drawer chats so "optimize"/"restart" act on it
   rather than on whatever the server would guess. Only valid while it belongs to this engine. */
function agentSelectedModel(eng){
  return eng===($('#ag-engine')?.value||'llama')?($('#ag-model')?.value||''):'';
}
function toggleAgentMenu(force){
  const p=$('#ag-menu-panel'),btn=$('#ag-menu-toggle');if(!p||!btn)return;
  const open=typeof force==='boolean'?force:p.hidden;
  p.hidden=!open;
  btn.setAttribute('aria-expanded',String(open));
  if(open){loadAgentActions();$('#ag-menu-filter')?.focus();}
}
function syncMenuExpandBtn(){
  const acc=$('#ag-menu-acc'),btn=$('#ag-menu-expand-all');if(!acc||!btn)return;
  const items=[...acc.querySelectorAll(':scope > details')];
  const allOpen=items.length>0&&items.every(d=>d.open);
  btn.setAttribute('aria-expanded',String(allOpen));
}
function renderAgentActionMenu(filterText=''){
  const acc=$('#ag-menu-acc');if(!acc)return;
  const q=(filterText||'').trim().toLowerCase();
  const byCat=new Map();
  AG_ACTIONS.forEach(a=>{
    const hay=(a.label+' '+a.description+' '+a.category+' '+a.id).toLowerCase();
    if(q&&!hay.includes(q))return;
    if(!byCat.has(a.category))byCat.set(a.category,[]);
    byCat.get(a.category).push(a);
  });
  acc.innerHTML='';
  if(!byCat.size){
    const empty=document.createElement('div');empty.className='hint';empty.style.padding='8px';
    empty.textContent='No matching actions.';acc.appendChild(empty);syncMenuExpandBtn();return;
  }
  let idx=0;
  for(const [cat,items] of byCat.entries()){
    const det=document.createElement('details');
    if(q||idx===0)det.open=true;
    const sum=document.createElement('summary');
    sum.textContent=cat+' ('+items.length+')';
    det.appendChild(sum);
    const grid=document.createElement('div');grid.className='ag-menu-grid';
    items.forEach(a=>{
      const b=document.createElement('button');b.type='button';b.className='ag-act-item';
      b.dataset.agMenuAct=a.id;
      const top=document.createElement('span');top.className='ag-act-item-top';
      const lbl=document.createElement('span');lbl.textContent=a.label;
      const badge=document.createElement('span');badge.className='tag '+(a.instant?'ok':'acc');
      badge.textContent=a.instant?'instant':'asks first';
      top.appendChild(lbl);top.appendChild(badge);
      const desc=document.createElement('span');desc.className='ag-act-item-desc';desc.textContent=a.description||'';
      b.appendChild(top);b.appendChild(desc);
      grid.appendChild(b);
    });
    det.appendChild(grid);
    acc.appendChild(det);
    idx++;
  }
  syncMenuExpandBtn();
}
async function loadAgentActions(force=false){
  if(AG_ACTIONS.length&&!force){renderAgentActionMenu($('#ag-menu-filter')?.value||'');return;}
  try{
    const d=await api('/api/agent/actions');
    AG_ACTIONS=d.actions||[];
    renderAgentActionMenu($('#ag-menu-filter')?.value||'');
  }catch(e){toast('Failed to load agent actions: '+e.message,'err')}
}
function closeAgentTemplateForm(){
  AG_ACTIVE_TPL=null;
  const f=$('#ag-tpl-form');if(f)f.hidden=true;
}
function formatTemplatePrompt(tpl,vals){
  let s=tpl.prompt_template||tpl.label;
  Object.entries(vals).forEach(([k,v])=>{s=s.replaceAll('{'+k+'}',String(v));});
  return s;
}
function readTemplateFormValues(){
  const vals={};
  if(!AG_ACTIVE_TPL)return vals;
  (AG_ACTIVE_TPL.fields||[]).forEach(f=>{
    const el=$('#ag-tf-'+f.name);if(!el)return;
    if(f.type==='checkbox')vals[f.name]=!!el.checked;
    else if(f.type==='number')vals[f.name]=Number(el.value||f.default||0);
    else vals[f.name]=(el.value||'').trim();
  });
  return vals;
}
const OPT_NAMES={llama:'llama.cpp',avalon:'Avalon',keyhole:'Keyhole',strata:'Strata',maya:'Maya',auto:'Automatic',balanced:'Balanced',fastest:'Fastest replies',low_latency:'Quickest to start',
  max_context:'Longest conversations',low_vram:'Lightest',multi_user:'Several people or apps',coding:'Coding',chat:'Everyday chat',fast_chat:'Quick chat',docs:'Long documents',long_doc:'Long documents',
  vision:'Questions about images',reasoning:'Hard questions',speed:'Fastest replies',short:'Quick check',standard:'Normal question',code:'Write code'};
function openAgentTemplate(actionId){
  const tpl=AG_ACTIONS.find(a=>a.id===actionId);
  if(!tpl){
    loadAgentActions().then(()=>{const t=AG_ACTIONS.find(a=>a.id===actionId);if(t)openAgentTemplate(actionId);});
    return;
  }
  if(tpl.instant||!(tpl.fields&&tpl.fields.length)){
    toggleAgentMenu(false);
    closeAgentTemplateForm();
    // one-click "Free GPU" unloads every engine: ask first like every other stop in the app
    if(tpl.id==='stop_all_engines'){
      confirmDlg('Stop all engines','Stop every running engine and unload its model?<br><br>A checkpoint is saved first so you can restore them.','Stop all',true)
        .then(ok=>{if(ok){USER_STOP_AT=Date.now();runAgentActionTemplate(tpl,{});}});
      return;
    }
    runAgentActionTemplate(tpl,{});
    return;
  }
  AG_ACTIVE_TPL=tpl;
  toggleAgentMenu(false);
  const form=$('#ag-tpl-form'),fieldsBox=$('#ag-tpl-fields');if(!form||!fieldsBox)return;
  $('#ag-tpl-title').textContent=tpl.label;
  $('#ag-tpl-desc').textContent=tpl.description||'';
  fieldsBox.innerHTML='';
  const curEng=currentAgentEngine();
  (tpl.fields||[]).forEach(f=>{
    const wrap=document.createElement('label');
    wrap.className='ag-tpl-field'+(f.type==='checkbox'?' chk':'');
    const id='ag-tf-'+f.name;
    let inp;
    if(f.type==='checkbox'){
      inp=document.createElement('input');inp.type='checkbox';inp.id=id;inp.checked=!!f.default;
      const sp=document.createElement('span');sp.textContent=f.label;
      wrap.appendChild(inp);wrap.appendChild(sp);
    }else if(f.type==='select'){
      const sp=document.createElement('span');sp.textContent=f.label;
      inp=document.createElement('select');inp.id=id;
      const defVal=(f.name==='engine')?curEng:(f.default||'');
      (f.options||[]).forEach(opt=>{
        const o=document.createElement('option');o.value=opt;o.textContent=OPT_NAMES[opt]||opt;
        if(opt===defVal)o.selected=true;
        inp.appendChild(o);
      });
      wrap.appendChild(sp);wrap.appendChild(inp);
    }else if(f.type==='model_select'){
      const sp=document.createElement('span');sp.textContent=f.label;
      inp=document.createElement('select');inp.id=id;
      const autoOpt=document.createElement('option');autoOpt.value='';autoOpt.textContent='(auto / active model)';
      inp.appendChild(autoOpt);
      (typeof MODELS!=='undefined'&&Array.isArray(MODELS)?MODELS:[]).forEach(m=>{
        const o=document.createElement('option');o.value=m.path||m.name;o.textContent=m.name+(m.quant?' ('+m.quant+')':'');
        inp.appendChild(o);
      });
      wrap.appendChild(sp);wrap.appendChild(inp);
    }else if(f.type==='number'){
      const sp=document.createElement('span');sp.textContent=f.label;
      inp=document.createElement('input');inp.type='number';inp.id=id;inp.value=f.default!=null?f.default:'';
      if(f.min!=null)inp.min=f.min;if(f.max!=null)inp.max=f.max;
      wrap.appendChild(sp);wrap.appendChild(inp);
    }else{
      const sp=document.createElement('span');sp.textContent=f.label;
      inp=document.createElement('input');inp.type='text';inp.id=id;inp.placeholder=f.placeholder||'';
      if(f.default)inp.value=f.default;
      if(f.required)inp.required=true;
      wrap.appendChild(sp);wrap.appendChild(inp);
    }
    fieldsBox.appendChild(wrap);
  });
  form.hidden=false;
  const firstInp=fieldsBox.querySelector('input[type="text"],input[type="number"],select');
  firstInp?.focus();
}
async function runAgentActionTemplate(tpl,params){
  const displayMsg=formatTemplatePrompt(tpl,params);
  appendAgentBubble('user',displayMsg);
  try{
    const eng=params.engine||currentAgentEngine();
    const r=await post('/api/agent/chat',{message:displayMsg,engine:eng,model:params.model||agentSelectedModel(eng),action_id:tpl.id,params,tab});
    if(r.llm)renderAgentLlmChip(r.llm);
    appendAgentBubble('bot',r.reply,r.actions||[]);
  }catch(e){appendAgentBubble('bot','Error: '+e.message);}
}

function toggleAgentDrawer(force){
  const dr=$('#agentdrawer');if(!dr)return;
  const wasFocusedInside=dr.contains(document.activeElement);
  dr.classList.toggle('open',typeof force==='boolean'?force:!dr.classList.contains('open'));
  const open=dr.classList.contains('open');
  $('#agentdrawerbtn')?.setAttribute('aria-expanded',String(open));
  if(open){$('#ag-sb-in')?.focus();loadAgentStatus();loadAgentActions();}
  else if(wasFocusedInside)$('#agentdrawerbtn')?.focus();
}
$('#agentdrawerbtn')?.addEventListener('click',()=>toggleAgentDrawer());
$('#ag-open-sidebar')?.addEventListener('click',()=>toggleAgentDrawer(true));
$('#ag-sb-close')?.addEventListener('click',()=>toggleAgentDrawer(false));
$('#ag-menu-toggle')?.addEventListener('click',()=>toggleAgentMenu());
$('#ag-sb-clear')?.addEventListener('click',async()=>{
  const box=$('#ag-sb-msgs');if(!box)return;
  try{await api('/api/agent/chat',{method:'DELETE'});}catch(e){toast('Clear failed: '+e.message,'err');return}
  box.innerHTML='<div class="agent-msg bot">Chat cleared. Ask me something, or pick from <b>Actions</b>.</div>';
});
$('#ag-menu-filter')?.addEventListener('input',e=>renderAgentActionMenu(e.target.value));
$('#ag-menu-expand-all')?.addEventListener('click',e=>{
  const btn=e.currentTarget,acc=$('#ag-menu-acc');if(!acc)return;
  const expand=btn.getAttribute('aria-expanded')!=='true';
  acc.querySelectorAll(':scope > details').forEach(d=>{d.open=expand;});
  btn.setAttribute('aria-expanded',String(expand));
});
$('#ag-menu-acc')?.addEventListener('toggle',e=>{
  if(e.target.matches('.ag-menu-acc > details'))syncMenuExpandBtn();
},{capture:true});
$('#ag-menu-acc')?.addEventListener('click',e=>{
  const b=e.target.closest('[data-ag-menu-act]');if(!b)return;
  openAgentTemplate(b.dataset.agMenuAct);
});
$('#ag-tpl-cancel')?.addEventListener('click',closeAgentTemplateForm);
$('#ag-tpl-insert')?.addEventListener('click',()=>{
  if(!AG_ACTIVE_TPL)return;
  const vals=readTemplateFormValues();
  $('#ag-sb-in').value=formatTemplatePrompt(AG_ACTIVE_TPL,vals);
  closeAgentTemplateForm();
  $('#ag-sb-in').focus();
});
$('#ag-tpl-form')?.addEventListener('submit',async e=>{
  e.preventDefault();
  if(!AG_ACTIVE_TPL)return;
  const tpl=AG_ACTIVE_TPL;
  const vals=readTemplateFormValues();
  closeAgentTemplateForm();
  await runAgentActionTemplate(tpl,vals);
});

async function runAgentAction(a){
  if((a.type==='apply'||a.type==='restore_checkpoint')
     &&!await confirmRelaunch(a.type==='apply'?'Use these settings':'Go back to your earlier settings',a.engine))return;
  if(a.type==='apply'){
    const r=await post('/api/agent/apply',{engine:a.engine,config:a.config,launch:true,goal:a.goal||'balanced'});
    toast('Applied (checkpoint '+r.checkpoint_id+')','ok');pollStatus(true);
  }else if(a.type==='start_tune'){
    await startTune({engine:a.engine,goal:a.goal||'balanced',model:a.model||''});
  }else if(a.type==='stop_tune'){
    await post('/api/agent/tune/stop',{rollback:!!a.rollback});
    loadAgentStatus();toast(a.rollback?'Stopped & rolled back':'Auto-tune stopped','ok');
  }else if(a.type==='restore_checkpoint'){
    await post('/api/agent/checkpoints/'+a.checkpoint_id+'/restore',{relaunch:true});
    toast('Restored '+a.checkpoint_id,'ok');pollStatus(true);
  }else if(a.type==='create_checkpoint'){
    const cp=await post('/api/agent/checkpoints',{engine:a.engine||currentAgentEngine(),label:'Chat checkpoint'});
    toast('Saved. Find it under Undo and saved settings','ok');loadAgentCheckpoints();
  }else if(a.type==='hf_pull'){
    await post('/api/hf/pull',{repo:a.repo,files:a.files||[],sizes:a.sizes||{}});
    toast('Queued '+(a.files||[]).length+' file(s) from '+a.repo,'ok');pollDownloads();
  }else if(a.type==='stop_engine'){
    const ep=a.engine==='avalon'||a.engine==='keyhole'?'/api/'+a.engine+'/stop':(a.engine==='strata'?'/api/strata/stop':(a.engine==='maya'?'/api/maya/stop':'/api/server/stop'));
    USER_STOP_AT=Date.now();await post(ep,{});toast('Stopped '+a.engine,'ok');pollStatus(true);
  }else if(a.type==='stop_all'){
    USER_STOP_AT=Date.now();const r=await post('/api/agent/chat',{message:'Stop all engines',engine:currentAgentEngine(),action_id:'stop_all_engines',tab});
    appendAgentBubble('bot',r.reply,r.actions||[]);pollStatus(true);
  }else if(a.type==='killswitch'){
    USER_STOP_AT=Date.now();const r=await post('/api/agent/thermal/action',{action:'killswitch'});
    toast(r.detail||'Stopped all engines','ok');pollStatus(true);
  }else if(a.type==='downshift'){
    const r=await post('/api/agent/thermal/action',{action:'downshift'});
    toast(r.detail||'Downshifted active engine','ok');pollStatus(true);
  }else if(a.type==='thermal_evaluate'){
    const r=await post('/api/agent/thermal/evaluate',{});
    toast('Thermal: '+r.state+' ('+(r.eff_temp_c||0)+'°C)','ok');
  }else if(a.type==='benchmark'){
    const r=await post('/api/benchmarks/run',{prompt_key:a.prompt_key||'short',max_tokens:a.max_tokens||128});
    toast('Benchmark: '+(r.gen_tps||r.tok_s||0)+' tok/s','ok');
  }else if(a.type==='sync_agents'){
    const agd=await api('/api/agents');
    const ids=(agd.agents||[]).map(x=>x.id);
    await post('/api/agents/sync',{agents:ids,source:a.source||'auto'});
    toast('Synced '+ids.length+' coding agents','ok');
  }else if(a.type==='heal'){
    const r=await post('/api/agent/heal',{engine:a.engine||currentAgentEngine()});
    toast(r.healed?'Engine healed & relaunched':(r.detail||'No fix applied'),r.healed?'ok':'warn');pollStatus(true);
  }else if(a.type==='maya_live'||a.type==='maya_think'){
    const notes=[];
    for(const s of (a.steps||[a])){
      if(s.type==='maya_ablate'){const r=await post('/api/maya/ablate',{config:s.config,on:!!s.on});notes.push('ablation '+(s.on?'on':'off')+' ('+r.note+')')}
      else{const r=await post('/api/maya/thinking-budget',{config:s.config,budget:s.budget|0});notes.push('thinking budget '+(s.budget?s.budget:'off')+' ('+r.note+')')}
    }
    toast('Maya: '+notes.join(', '),'ok',6000);if(typeof loadMaya==='function')loadMaya();
  }else if(a.type==='maya_ablate'){
    const r=await post('/api/maya/ablate',{config:a.config,on:!!a.on});
    toast('Ablation '+(a.on?'on':'off')+' · '+r.note,'ok',r.live?4000:8000);if(typeof loadMaya==='function')loadMaya();
  }else if(a.type==='open_tab'){
    setTab(a.tab||'agent');
  }else if(a.type==='open_section'){
    openSection(a.tab,a.section);
  }else if(a.type==='open_vram'){
    setTimeout(vsToggle,0);      // after this click, which would close the popover again
  }else if(a.type==='open_template'){
    toggleAgentDrawer(true);openAgentTemplate(a.action_id);
  }else if(a.type==='send_chat'){
    toggleAgentDrawer(true);await sendAgentChat(a.message||'');
  }
}
function appendAgentBubble(role,text,actions){
  const box=$('#ag-sb-msgs');if(!box)return;
  const div=document.createElement('div');
  div.className='agent-msg '+(role==='user'?'usr':'bot');
  // agent replies are markdown (**bold**, `code`, lists): render them instead of showing the markup
  if(role==='user')div.textContent=text;else div.innerHTML=md(text);
  if(actions&&actions.length){
    const acts=document.createElement('div');acts.className='agent-acts';
    actions.forEach((a,idx)=>{
      const b=document.createElement('button');b.type='button';
      b.className='btn xs'+(idx===0?' primary':'');
      b.textContent=a.label;
      b.addEventListener('click',async()=>{
        b.disabled=true;
        try{
          await runAgentAction(a);
        }catch(err){toast('Action failed: '+err.message,'err')}
        b.disabled=false;
      });
      acts.appendChild(b);
    });
    div.appendChild(acts);
  }
  box.appendChild(div);
  box.scrollTop=box.scrollHeight;
}
async function sendAgentChat(text){
  const msg=(text||$('#ag-sb-in').value||'').trim();if(!msg)return;
  $('#ag-sb-in').value='';
  closeAgentTemplateForm();
  appendAgentBubble('user',msg);
  try{
    const eng=currentAgentEngine();
    const r=await post('/api/agent/chat',{message:msg,engine:eng,model:agentSelectedModel(eng),tab});
    if(r.llm)renderAgentLlmChip(r.llm);
    appendAgentBubble('bot',r.reply,r.actions||[]);
  }catch(e){appendAgentBubble('bot','Error: '+e.message);}
}
$('#ag-sb-form')?.addEventListener('submit',e=>{e.preventDefault();sendAgentChat();});
$('#ag-sb-in')?.addEventListener('keydown',e=>{
  if(e.key==='Enter'){
    e.preventDefault();
    if(e.isComposing||e.keyCode===229)return;
    $('#ag-sb-form')?.requestSubmit();
  }
});
$$('[data-ag-tpl]').forEach(b=>b.addEventListener('click',()=>openAgentTemplate(b.dataset.agTpl)));
$('#ag-quickpick').addEventListener('change',e=>{const v=e.target.value;e.target.value='';if(v)openAgentTemplate(v)});

/* ============================== home: quick setup & checkup ============================== */
let QS=null,QSJ=null,QS_TIMER=null,QS_USE='chat',QS_PICK='',QS_ENGINE='',QS_NEW=false,CHK=null;
try{QS_USE=localStorage.getItem('ic.use')||'chat'}catch(_){}
const GLOSS_NAME={moe:'MoE',vram:'VRAM',gguf:'GGUF','kv cache':'KV cache'};
async function loadHome(){
  try{QS=await api('/api/quickstart?use='+encodeURIComponent(QS_USE));QSJ=QS.job;QS_USE=QS.use}
  catch(e){$('#qs-body').innerHTML='<div class="empty"><b>Could not look at this computer</b>'+esc(e.message)+'</div>';return}
  $('#qs-gloss').innerHTML=Object.entries(QS.glossary).map(([k,v])=>'<dt>'+esc(GLOSS_NAME[k]||k[0].toUpperCase()+k.slice(1))+'</dt><dd>'+esc(v)+'</dd>').join('');
  const m=QS.machine;
  $('#qs-machine').innerHTML='<p style="margin:0 0 6px"><b>'+esc(m.sentence)+'.</b></p><p class="hint" style="margin:0 0 10px">'+esc(m.means)+'</p><div class="kvs">'
    +(m.cpu_threads?'<span class="tag">Processor: <b>'+esc(m.cpu_threads)+' threads</b></span>':'')
    +(m.disk_free_gb!=null?'<span class="tag'+(m.disk_free_gb<15?' warn':'')+'">Free disk space: <b>'+esc(m.disk_free_gb)+' GB</b></span>':'')
    +'<span class="tag'+(QS.engine.installed||QS.engine.avalon||QS.engine.keyhole||ACTIVE?'':' warn')+'">Engine: <b>'+([QS.engine.installed?'llama.cpp':'',QS.engine.avalon?'Avalon':'',QS.engine.keyhole?'Keyhole':''].filter(Boolean).join(', ')+' ready').replace(/^ ready$/,ACTIVE?'running':'not installed yet')+'</b></span>'
    +'<span class="tag">Models: <b>'+n0(QS.models_count)+'</b></span></div>';
  await loadCheckup();
  if(QSJ.state==='running')qsPollJob();
}
async function loadCheckup(){
  try{CHK=await api('/api/agent/checkup')}catch(e){return}
  const f=CHK.findings,bad=f.some(x=>x.level==='problem'||x.level==='warn');
  $('#nd-home').className='ndot'+(bad?' warn':'');
  // "Set it up for me" is the card right above, so those findings need no button of their own
  const html=f.map((x,i)=>'<div class="chk '+x.level+'"><span class="ndot '+({problem:'err',warn:'warn',ok:'ok'}[x.level]||'')+'" aria-hidden="true"></span><div><b>'+esc(x.title)+'</b><span class="hint">'+esc(x.detail)+'</span></div>'
    +(x.action&&!(x.action.type==='open_tab'&&x.action.tab==='home')?'<button type="button" class="btn xs" data-chk="'+i+'">'+esc(x.action.label)+'</button>':'')+'</div>').join('');
  const box=$('#qs-checks');if(box._h!==html){box._h=html;box.innerHTML=html}
  qsDraw();
}
// Quick setup announces its own end; the steps inside it stay quiet.
const qsOwns=t=>!!(QSJ&&QSJ.started&&t>=QSJ.started-1&&(!QSJ.finished||t<=QSJ.finished));
const qsEngine=p=>p.engines.includes(QS_ENGINE)?QS_ENGINE:p.engines[0];
const qsPick=()=>[QS.pick,...QS.alternatives].find(x=>x&&x.id===QS_PICK)||QS.pick;
function qsStepsHtml(j){
  const ic={done:'✓',running:'●',failed:'✕',cancelled:'–',skipped:'–',pending:'○'};
  return '<ol class="qsteps">'+j.steps.map(s=>'<li class="st-'+s.state+'"><span aria-hidden="true">'+ic[s.state]+'</span><div><b>'+esc(s.label)+'</b>'
    +(s.detail?'<span class="hint">'+esc(s.detail)+'</span>':'')+(s.state==='running'&&s.pct!=null?'<div class="meter"><i style="width:'+s.pct+'%"></i></div>':'')+'</div></li>').join('')+'</ol>';
}
function qsDraw(){
  if(!QS)return;
  const j=QSJ||{},act=CHK&&CHK.env.active;let h;
  if(j.state==='running'){
    h='<div class="hd"><h2>Setting up '+esc(j.pick.name)+'</h2><button class="btn sm" data-qs="cancel"'+(j.cancel?' disabled':'')+'>'+(j.cancel?'Stopping…':'Stop')+'</button></div>'
      +qsStepsHtml(j)+'<p class="hint">You can leave this page. It keeps going.</p>';
  }else if((j.state==='failed'||j.state==='cancelled')&&!QS_NEW){
    h='<div class="hd"><h2>'+(j.state==='failed'?'Setup did not finish':'Setup stopped')+'</h2></div><p class="verdict '+(j.state==='failed'?'err':'')+'">'+esc(j.error)+'</p>'+qsStepsHtml(j)
      +'<div class="actrow"><button class="btn primary" data-qs="retry">Try again</button><button class="btn" data-qs="new">Choose another model</button>'
      +(j.state==='failed'?'<button class="btn" data-qs="ask">Ask the agent why</button>':'')+'</div>';
  }else if(act&&!QS_NEW){
    const mine=j.state==='done'&&j.result&&j.result.path===act.model,tok=(mine&&j.result.tok_s)||act.tok_s;
    h='<div class="hd"><h2>'+(act.ready?'You\'re ready to go':'Almost ready')+'</h2></div>'
      +'<p class="verdict '+(act.ready?'ok':'')+'"><b>'+esc(act.name)+'</b> '+(act.ready?'is running on this computer'+(tok?' and writes about '+esc(tok)+' tokens per second':'')+'.':'is starting. Large models can take a few minutes.')+'</p>'
      +'<div class="actrow"><button class="btn primary" data-qs="chat"'+(act.ready?'':' disabled')+'>Start chatting</button>'
      +(act.engine==='keyhole'?'':'<button class="btn" data-qs="tune">Tune it for me</button>')+'<button class="btn" data-qs="apps">Use it in other apps</button><button class="btn ghost" data-qs="new">Set up another model</button></div>'
      +(act.settings&&act.settings.length?'<details class="more"><summary>How it is set up</summary>'+settingsHtml(act.settings)+'</details>':'')
      +(mine&&j.report?'<details class="more"><summary>What fine-tuning found</summary><div class="report">'+tuneReportHtml(j.report)+(j.report.undo_checkpoint?'<div class="actrow"><button class="btn sm" data-qs="undo">Undo</button></div>':'')+'</div></details>':'');
  }else{
    const p=qsPick(),alts=[QS.pick,...QS.alternatives].filter(Boolean),en=p&&qsEngine(p),inst=en==='llama'&&!QS.engine.installed;
    h='<div class="hd"><h2>'+(QS.models_count?'Start a model':'Let\'s get you started')+'</h2>'+(act?'<button class="btn sm ghost" data-qs="back">Back</button>':'')+'</div>'
      +'<div class="qsform"><div class="field"><label for="qs-use">What do you want to use it for?</label><select id="qs-use">'
      +QS.uses.map(u=>'<option value="'+esc(u.id)+'"'+(u.id===QS.use?' selected':'')+'>'+esc(u.label)+'</option>').join('')+'</select></div>'
      +(p?'<div class="field"><label for="qs-model">Model</label><select id="qs-model">'
        +alts.map((x,i)=>'<option value="'+esc(x.id)+'"'+(x.id===p.id?' selected':'')+'>'+esc(x.name)+(i?'':' (recommended)')+' · '+(x.local?'already here':x.size_gb.toFixed(1)+' GB')+' · '+esc(x.speed.toLowerCase())+'</option>').join('')+'</select></div>':'')
      +(p&&(p.engines.length>1||en!=='llama')?'<div class="field"><label for="qs-engine">Engine</label><select id="qs-engine">'
        +p.engines.map((x,i)=>'<option value="'+esc(x)+'"'+(x===en?' selected':'')+'>'+esc(QS.engine_names[x])+(i?'':' (recommended)')+'</option>').join('')+'</select></div>':'')+'</div>'
      +(p?'<div class="qspick"><b>'+esc(p.name)+'</b><p>'+esc(p.why)+'</p><p class="hint">'+esc(p.fit_text)+'. Speed here: '+esc(p.speed.toLowerCase())+'. Remembers about '+n0(Math.round(p.ctx*0.75/1000)*1000)+' words of conversation.</p></div>'
        +(en==='keyhole'?'<p class="hint">Keyhole sets itself up, so there is nothing to fine-tune. It answers in text only.'+(p.helper_gb?' First it downloads a helper ('+p.helper_gb+' GB) that makes this model write much faster.':'')+'</p>':'<label class="switch"><input type="checkbox" id="qs-tune"><span class="track"></span><span class="hint">Also fine-tune the speed afterwards (a few more minutes)</span></label>')
        +'<div class="actrow"><button class="btn primary" data-qs="go">'+(p.local?'Start it with the best settings':'Set it up for me')+'</button><span class="hint">'
        +(p.local?(inst?'Installs llama.cpp first. ':''):'Downloads '+p.size_gb.toFixed(1)+' GB'+(inst?' and installs llama.cpp':'')+'. ')+'The settings are worked out for you.</span></div>'
        :'<p class="verdict warn" style="margin-top:1rem">'+esc(QS.note)+'</p><div class="actrow"><button class="btn" data-qs="search">Search for a model</button></div>');
  }
  const box=$('#qs-body');
  if(box._h===h||(box.contains(document.activeElement)&&document.activeElement.tagName==='SELECT'))return;   // never close an open dropdown
  const open=$$('details[open]>summary',box).map(x=>x.textContent),tune=$('#qs-tune'),on=!!(tune&&tune.checked);
  box._h=h;box.innerHTML=h;
  $$('details>summary',box).forEach(x=>{if(open.includes(x.textContent))x.parentElement.open=true});
  if($('#qs-tune'))$('#qs-tune').checked=on;
}
async function qsPollJob(){
  if(QS_TIMER)return;
  try{QSJ=await api('/api/quickstart/job')}catch(e){return}
  if(QSJ.state!=='running'||QS_TIMER){qsDraw();return}
  QS_TIMER=setInterval(()=>{if(document.hidden)return;poll('quickstart',async()=>{
    QSJ=await api('/api/quickstart/job');
    if(tab==='home')qsDraw();
    drawJobs();
    if(QSJ.state==='running')return;
    clearInterval(QS_TIMER);QS_TIMER=null;QS_NEW=false;
    const ok=QSJ.state==='done';
    toast(ok?QSJ.result.name+' is ready':QSJ.error,ok?'ok':QSJ.state==='failed'?'err':'info',10000,
      {actions:[ok?{label:'Start chatting',run:()=>setTab('chat')}:{label:'Open Home',run:()=>setTab('home')}]});
    await Promise.all([loadModels(),pollStatus(true),loadSetup()]);loadHome();
  })},1500);
}
async function qsStart(pick,use,tune,engine){
  const cur=ACTIVE?ACTIVE.alias||'The running model':AV&&AV.running?(AV.model||'The model')+' in Avalon':KH&&KH.running?KH.model+' in Keyhole':'';
  if(cur&&!await confirmDlg('Replace the running model','<b>'+esc(cur)+'</b> keeps running until the new one is ready to start. Then it is stopped.','Continue',false))return;
  QSJ=await post('/api/quickstart/start',{use,pick,tune,engine,confirm:true});
  QS_NEW=false;qsDraw();qsPollJob();
}
$('#qs-recheck').addEventListener('click',async e=>{const b=e.currentTarget;b.disabled=true;await loadHome();b.disabled=false});
$('#qs-checks').addEventListener('click',async e=>{const b=e.target.closest('[data-chk]');if(!b)return;
  try{await runAgentAction(CHK.findings[+b.dataset.chk].action)}catch(err){toast(err.message,'err')}});
$('#qs-body').addEventListener('change',e=>{
  if(e.target.id==='qs-use'){QS_USE=e.target.value;QS_PICK='';try{localStorage.setItem('ic.use',QS_USE)}catch(_){}e.target.blur();loadHome()}
  if(e.target.id==='qs-model'){QS_PICK=e.target.value;QS_ENGINE='';e.target.blur();qsDraw()}
  if(e.target.id==='qs-engine'){QS_ENGINE=e.target.value;e.target.blur();qsDraw()}
});
$('#qs-body').addEventListener('click',async e=>{
  const b=e.target.closest('[data-qs]');if(!b)return;
  const a=b.dataset.qs;
  if(a==='chat')return setTab('chat');
  if(a==='apps')return setTab('requests');
  if(a==='search')return setTab('hf');
  if(a==='ask'){toggleAgentDrawer(true);return sendAgentChat('Diagnose last crash')}
  if(a==='new'){QS_NEW=true;return qsDraw()}
  if(a==='back'){QS_NEW=false;return qsDraw()}
  b.disabled=true;
  try{
    if(a==='go')await qsStart(qsPick().id,QS.use,!!($('#qs-tune')&&$('#qs-tune').checked),qsEngine(qsPick()));
    else if(a==='retry')await qsStart(QSJ.pick.id,QSJ.use,QSJ.tune,QSJ.pick.engine);
    else if(a==='undo')await runAgentAction({type:'restore_checkpoint',checkpoint_id:QSJ.report.undo_checkpoint,engine:QSJ.pick.engine});
    else if(a==='cancel'){await post('/api/quickstart/cancel');QSJ.cancel=true;qsDraw()}
    else if(a==='tune')await startTune({engine:CHK.env.active.engine,goal:'balanced',model:CHK.env.active.engine==='llama'?CHK.env.active.model:''});
  }catch(err){toast(err.message,'err')}
  if(b.isConnected&&a!=='cancel')b.disabled=false;
});

/* ============================== help: one sentence for every setting ============================== */
const HELP={
  // launch dialog
  'ld-preset':'Automatic puts as much as possible on the graphics card. The others force a placement.',
  'ld-ctx':'How much text the model can keep in mind at once. 1,000 tokens is about 750 words. Longer needs more memory.',
  'ld-ngl':'How many layers of the model go on the graphics card. 99 means all of them, which is fastest. Lower it only if the model does not fit.',
  'ld-threads':'How much of your processor to use. 0 picks for you. It only matters when part of the model runs on the processor.',
  'ld-fa':'A faster way of doing the same math that also saves memory. Leave it on automatic.',
  'ld-ctk':'Stores the conversation in less memory. q8_0 halves it with no visible loss. q4_0 quarters it and can lose detail in very long chats. K and V are its two halves.',
  'ld-parallel':'How many requests it answers at the same time. They share the conversation length. 1 is right for one person.',
  'ld-batch':'How much of your prompt is read in one go: at most the first number, in steps of the second. Bigger reads long prompts faster but needs memory.',
  'ld-ncmoe':'For Mixture of Experts models: rarely used parts of this many layers stay in normal memory so the rest fits on the card. 0 keeps everything on the card.',
  'ld-draft':'A tiny model that guesses the next words so the big one only checks them. Files next to the model are found automatically. Blank is off.',
  'ld-draftmax':'How many words the helper guesses ahead. Too many wastes time on wrong guesses.',
  'ld-ot':'Puts parts of the model somewhere by name, e.g. .ffn_.*_exps.=CPU. Only if you followed a guide.',
  'ld-tsplit':'With several graphics cards: how much each one gets, e.g. 3,1. Blank decides automatically.',
  'ld-tbatch':'Processor threads used while reading the prompt. 0 uses the same number as above.',
  'ld-keep':'When a chat gets too long, the oldest text is dropped. This many tokens from the start are always kept.',
  'ld-jinja':'Uses the chat format stored in the model. Turn it off only for old models that answer strangely.',
  'ld-mlock':'Keep locked: the system can never move the model to disk, but it can run out of memory. Load fully: slower start, can help on slow disks. Leave both off if you are not sure.',
  'ld-extra':'Anything else you want to pass to llama-server, exactly as on the command line.',
  'lk-spec_type':'How the word-guessing helper works. Automatic matches the file it finds.',
  'lk-device_draft':'Which device runs the helper. Blank uses the same as the model.',
  'lk-gpu_layers_draft':'How much of the helper goes on the graphics card. 0 keeps it in normal memory.',
  'lk-n_cpu_moe_draft':'The same as for the main model, but for the helper.',
  'lk-ctk_draft':'Conversation compression for the helper.',
  'lk-reasoning':'Whether the model may think before it answers. Better answers, slower start.',
  'lk-reasoning_format':'Whether apps get the thinking separately from the answer. The default works with most apps.',
  'lk-reasoning_effort':'More effort gives better answers to hard questions but takes longer. Not every model supports it.',
  'lk-reasoning_budget':'The most tokens it may spend on thinking. 0 is none, -1 is no limit.',
  'lk-reasoning_budget_message':'Added when the thinking limit is reached, to make it start answering.',
  'lk-chat_template':'Forces one of llama.cpp\'s own chat formats. Only if the model\'s own format is broken.',
  'lk-chat_template_file':'Path to a chat format file (.jinja) you downloaded.',
  'lk-tools':'Tools the server itself offers to the model, as a comma-separated list, or all. Some can read files or run commands, so leave it off unless you need them.',
  'lk-cache_reuse':'Reuses text it has already read, in pieces of at least this many tokens. Helps coding tools. 0 is off.',
  'lk-cache_ram':'Normal memory for remembering earlier chats so they continue faster. -1 is no limit.',
  'lk-ctx_checkpoints':'How many points in a chat it can jump back to without reading everything again.',
  'lk-kv_unified':'Lets simultaneous requests share one pool of conversation memory instead of a fixed part each.',
  'lk-slot_save_path':'Where saved conversation states go. "off" disables saving.',
  'lk-sleep_idle_seconds':'Frees memory after this long without a request and wakes up on the next one.',
  'lk-fit_target':'Used when llama.cpp places the model itself: how much memory it leaves free on each card.',
  'lk-fit_ctx':'Used when llama.cpp places the model itself: it never goes below this conversation length.',
  'lk-swa_full':'Three switches for special cases. The first uses more memory, the second saves graphics memory but is slower, the last hides llama.cpp\'s own web page.',
  // keyhole
  'kh-model':'The Qwen4 35B and Muse Glimmer 1.5 files in your model folders that Keyhole says it can run.',
  'kh-ctx':'How much text it can keep in mind at once. The longer ones cost almost no speed on a 20 GB card.',
  // strata
  'st-preset':'A saved set of options. Picking one fills in the rest.',
  'st-family':'Which kind of model to run. Automatic lets Strata decide.',
  'st-model':'Which compressed version to use, e.g. q2_0. Blank lets Strata pick one.',
  'st-modelpath':'Folder or .gguf file you already have, so nothing is downloaded.',
  'st-context':'How much text it can keep in mind at once. Longer needs more memory.',
  'st-kv':'Stores the conversation in less memory. int8 is a good balance, q4_0 is the smallest, fp16 is uncompressed.',
  'st-parallel':'How many requests it answers at the same time. "fit to card" lets Strata decide.',
  'st-vision':'Whether it can look at images, and whether that part runs on the graphics card or the processor.',
  'st-mtp':'Some models can guess their own next words to go faster. Automatic uses it when available.',
  'st-drafting':'Which method guesses the next words. Automatic picks one for the model.',
  'st-tune':'Strata can test settings itself before it starts. Quick takes less time, thorough tries more.',
  'st-access':'local: only this computer. lan: your network. cloudflare and tailscale: reachable from outside through that service.',
  'st-port':'The network port it answers on. Blank uses 8080 or the next free one.',
  'st-gpu':'Which cards to use, counted from 0, e.g. 0,1. Blank uses all of them.',
  'st-savepreset':'Give these options a name to use them again.',
  'st-set':'key=value pairs passed straight to the engine. Only if you followed a guide.',
  'st-restart':'Restart replaces a running Strata. Tune again repeats its own tests. A new key locks out apps that use the old one. Without a key, anyone who can reach the port can use it.',
  // avalon
  'av-ctx':'How much text it can keep in mind at once. Longer needs more memory.',
  'av-batch':'How much of your prompt is read in one go, and in steps of how much. Bigger is faster for long prompts but needs memory.',
  'av-ctk':'Stores the conversation in less memory. q8_0 halves it with no visible loss, q4_0 quarters it.',
  'av-draft':'How many words it guesses ahead, and in steps of how much. 0 turns guessing off.',
  'av-np':'How many requests it answers at the same time.',
  'av-device':'Which AMD card runs it. The first card is right for most computers. Integrated graphics can lack features Avalon needs.',
  'av-ngl':'Leave empty: Avalon measures your card and places what fits. A fixed number only works if that much really fits.',
  'av-cmoe':'Keeps the rarely used parts of this many layers in normal memory. 999 keeps all of them there, which helps when the model is far bigger than your card. Empty lets Avalon decide.',
  'av-fa':'A faster way of doing the same math that also saves memory. Leave it on.',
  'av-threads':'For the parts that stay on the processor. The number of real cores (not threads) is usually best.',
  'av-mlock':'Stops the system from moving the model to disk. Leave it off unless you have much more memory than the model needs.',
  // router
  'rt-max':'How many models may stay loaded. When another is needed, the one unused the longest is unloaded. 0 is no limit.',
  'rt-margin':'Graphics memory, in MB, that is never filled with models. auto estimates it, 0 turns this off.',
  'rt-stopto':'How long a model gets to finish before it is stopped.',
  'rt-autoload':'On: the first request for a model loads it. Off: you load models here by hand.',
  // compare
  'ab-a':'The first setup to test: a saved one, a last-good one, a checkpoint or what runs now.',
  'ab-b':'The second setup to test.',
  'ab-runs':'More tests give a more reliable result but take longer.',
  'ab-prefill':'Also measures how fast a prompt this long is read. 0 skips it.',
  // notifications
  'nt-tg-on':'Messages through a Telegram bot. You need the bot\'s token and your chat id.',
  'nt-ntfy-on':'Phone notifications through ntfy.sh or your own ntfy server. Pick a topic name nobody can guess.',
  'nt-wh-on':'Sends each event as JSON to a web address of yours.',
  'nt-events':'Which things you want to hear about.',
  // optimizer
  'ag-model':'The model to tune. By default the one that is running, or else your pinned one.',
  'ag-goal':'Settings are always a trade-off. This decides what wins.',
  'ag-effort':'Each test restarts the model once. More tests take longer but can find better settings.',
  'ag-engine':'The program that runs the model. If you are not sure, it is llama.cpp.',
  'ag-minctx':'Never go below this conversation length.',
  'ag-headroom':'Leave this much graphics memory free for games or other apps.',
  'ag-trials':'The exact number behind "How thorough?".',
  'ag-prompt':'Describe what you want. Numbers such as "64k" or "leave 4 GB free" are understood.',
  'ag-route-task':'What you want to do. The agent weighs size, speed and abilities of your models.',
  'ag-spec-model':'The model to test with helpers.',
  'ag-prov-select':'Where the AI model that answers questions runs.',
  'ag-prov-key':'The secret key from your provider\'s website. It is stored on this computer and sent only to that provider.',
  'ag-prov-model':'Which model of the provider to use.',
  'ag-prov-url':'Filled in for known providers. Change it only for your own server.',
  'ag-prov-headers':'Extra HTTP headers some providers want.',
  'tg-warn':'First step: fans to maximum and less power.',
  'tg-throttle':'Second step: restart with lighter settings.',
  'tg-kill':'Last step: stop every model.',
  'tg-cool':'Once it is cooler than this, fans and power go back to automatic.',
  'tg-pwrpct':'Less power means less heat and slightly slower replies.',
  'tg-vrampct':'Warns when another app fills up the graphics card.',
  // settings
  'set-dirs':'One folder per line. Subfolders are searched too. Downloads go to the first one.',
  'set-bin':'Filled in by Engine setup. Change it only to use your own build.',
  'set-ctx':'Used for models that have no settings of their own.',
  'set-port':'Models started here use this port or one of the nine after it.',
  'set-modelhost':'On: phones and other computers on your network can use the models. Off: only this computer. llama.cpp models started here have no password, so keep it off on shared networks.',
  'set-idle':'Frees the memory when nothing was asked for this long. 0 keeps the model loaded.',
  'set-reserve':'Never planned for models, so your desktop and other apps stay smooth.',
  'set-hftok':'Only for models that ask you to accept terms on huggingface.co. Create one there under Access Tokens.',
  'set-stratabin':'Blank finds it by itself.',
  'set-strataalias':'The name coding tools show. Blank uses the name of the model you started last.',
  'set-stratakey':'Strata makes its own key, and the panel and a protected proxy find it by themselves. Fill this in only if you manage the key yourself.',
  // proxy
  'rq-enabled':'Off means the addresses above do not answer.',
  'rq-port':'The number at the end of the address. Change it if another program uses 8800.',
  'rq-bind':'Empty: only apps on this computer. 0.0.0.0: also other devices on your network. Set a password then.',
  'rq-qto':'How long a request waits while a model is loading before it fails.',
  'rq-key':'Apps must send this as their API key. Leave it empty if only this computer can connect.',
  'rq-capture':'Keeps what was sent and answered so you can look at it below. In memory only, never saved.',
  // remote
  'rm-name':'Any name you like.',
  'rm-url':'Where llama-server answers on the other computer, including the port.',
  'rm-key':'Only if the other server was started with a key.',
  'rm-prio':'If several computers could answer and nothing runs here, the highest number is used.',
  'rm-enabled':'Off keeps it in the list but ignores it.',
  'rm-sshhost':'Lets the panel start and stop the service over there. Needs SSH with a key.',
  'rm-sshuser':'Your user name on the other computer.',
  'rm-sshunit':'The systemd user service that runs llama-server there.',
  'rm-rpc':'Experimental: lends the other computer\'s memory to a model here. Usually slower than running locally.',
};
function addHelp(){
  $$('.field').forEach(f=>{
    const c=f.querySelector('input[id],select[id],textarea[id],div[id]'),t=c&&HELP[c.id],l=f.querySelector(':scope > label');
    if(!t||!l||f.querySelector('.q'))return;
    const q=document.createElement('button'),p=document.createElement('p'),id='help-'+c.id;
    q.type='button';q.className='q';q.textContent='?';q.setAttribute('aria-label','What is this?');q.setAttribute('aria-expanded','false');q.setAttribute('aria-controls',id);
    p.className='hint helptxt';p.id=id;p.hidden=true;p.textContent=t;
    q.addEventListener('click',e=>{e.preventDefault();p.hidden=!p.hidden;q.setAttribute('aria-expanded',String(!p.hidden))});
    if(l.classList.contains('switch')){const w=document.createElement('div');w.className='swrow';l.replaceWith(w);w.append(l,q)}
    else l.appendChild(q);
    f.appendChild(p);
  });
}

/* ============================== global jobs chip ============================== */
function drawJobs(){
  const box=$('#jobs');if(!box)return;
  const jobs=[];
  const ts=TUNE_ST&&TUNE_ST.running&&TUNE_ST.session;
  if(ts)jobs.push({t:'agent',txt:'tuning '+(ts.completed_trials||0)+'/'+(ts.max_trials||'?')});
  if(QSJ&&QSJ.state==='running')jobs.push({t:'home',txt:'setting up'});
  if(EVAL_PROG&&EVAL_PROG.running)jobs.push({t:'server',txt:'eval '+(EVAL_PROG.task||'running')});
  const J=SETUP&&SETUP.job;
  if(J&&J.state==='running')jobs.push({t:'settings',txt:(J.name||'setup')+' running'});
  if(DL_ACTIVE>0)jobs.push({t:'hf',txt:DL_ACTIVE+' download'+(DL_ACTIVE>1?'s':'')});
  if(typeof lgJobPill==='function'){const lj=lgJobPill();if(lj)jobs.push(lj);}
  box.innerHTML=jobs.map(j=>'<button type="button" class="pill warn job" data-jobtab="'+j.t+'" title="Open '+esc(TAB_TITLES[j.t]||j.t)+'">'
    +'<span class="dot"></span>'+esc(j.txt)+'</button>').join('');
  box.classList.toggle('hide',!jobs.length);
}
$('#jobs').addEventListener('click',e=>{const b=e.target.closest('[data-jobtab]');if(b)setTab(b.dataset.jobtab)});
async function pollJobs(){
  const tasks=[];
  if(tab!=='agent')tasks.push(api('/api/agent/status').then(d=>{renderAgentLlmChip(d.llm);renderTuneStatus(d.tune)}).catch(()=>{}));
  if(!EVALPOLL)tasks.push(api('/api/eval/status').then(p=>{paintEvalStatus(p);if(p&&p.running)startEvalPoll()}).catch(()=>{}));
  if(!DLTIMER)tasks.push(pollDownloads());
  if(SETUP&&SETUP.job&&SETUP.job.state==='running'&&!SETUPTIMER)tasks.push(loadSetup());
  if(typeof lgPollJob==='function')tasks.push(lgPollJob());
  await Promise.all(tasks);
  drawJobs();
}

/* ============================== polling & keys ============================== */
let TICKS=0,VITALS_AT=0;
function tick(){
  if(document.hidden)return;
  TICKS++;
  poll('status',()=>pollStatus());
  poll('telemetry',pollTelemetry);
  if(tab==='strata'){poll('strata',loadStrata);poll('strataTele',pollStrataTelemetry);}
  if(tab==='avalon')poll('avalon',()=>loadAvalon());
  if(tab==='agent')poll('agent',loadAgentStatus);
  if(tab==='keyhole')poll('keyhole',()=>loadKeyhole());
  if(tab==='maya')poll('maya',loadMaya);
  if(tab==='home'&&TICKS%4===0&&!(QSJ&&QSJ.state==='running'))poll('home',loadCheckup);
  if(TICKS%2===0)poll('jobs',pollJobs);
  if(TICKS%(engLoading()?2:4)===0)poll('engines',()=>pollEngines());
}
setInterval(tick,2500);
// One vitals timer: 2 s while the Vitals tab is open, 5 s otherwise (feeds the rail meter).
setInterval(()=>{
  if(document.hidden)return;
  const every=tab==='vitals'?2000:5000;
  if(Date.now()-VITALS_AT<every-200)return;
  VITALS_AT=Date.now();poll('vitals',refreshVitals);
},1000);
setInterval(()=>{if(!document.hidden&&tab==='server')poll('log',refreshLog)},1500);
setInterval(()=>{if(!document.hidden&&tab==='strata')poll('stlog',refreshStrataLog)},1500);
setInterval(()=>{if(!document.hidden&&tab==='avalon')poll('avlog',refreshAvalonLog)},1500);
setInterval(()=>{if(!document.hidden&&tab==='keyhole')poll('khlog',refreshKeyholeLog)},1500);
setInterval(()=>{if(!document.hidden&&tab==='maya')poll('mayalog',refreshMayaLog)},1500);
async function refreshAvalonLog(){
  try{const d=await api('/api/avalon/log');AVLOGTEXT=d.log||'';paintFilteredLog($('#avalonlog'),AVLOGTEXT,'#avlogfilter','#avlogauto','#avlogn')}catch(e){}
}
document.addEventListener('visibilitychange',()=>{if(!document.hidden){pollStatus();pollTelemetry();refreshVitals()}});
document.addEventListener('keydown',e=>{
  if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){
    e.preventDefault();
    if($('#cmdpal').open)$('#cmdpal').close();else openPalette();
    return;
  }
  if(e.metaKey||e.ctrlKey||e.altKey)return;
  if($$('dialog[open]').length)return;
  const menu=e.key==='Escape'&&e.target.closest?.('details.menu[open]');
  if(menu){menu.open=false;menu.querySelector('summary').focus();return;}
  if(e.key==='Escape'&&$('#agentdrawer')?.classList.contains('open')){
    const acts=$('#ag-menu-panel');
    if(acts&&!acts.hidden&&$('#agentdrawer').contains(document.activeElement)){toggleAgentMenu(false);$('#ag-menu-toggle')?.focus();return;}
    toggleAgentDrawer(false);$('#agentdrawerbtn')?.focus();return;
  }
  const t=e.target,typing=t&&(t.tagName==='INPUT'||t.tagName==='TEXTAREA'||t.tagName==='SELECT'||t.isContentEditable);
  if(e.key==='Escape'&&document.body.classList.contains('nav-open')){closeNav();return;}
  if(e.key==='/'&&!typing){
    e.preventDefault();
    if(tab==='hf')$('#hfq').focus();else if(tab==='server')$('#logfilter').focus();else if(tab==='strata')$('#stlogfilter').focus();else if(tab==='avalon')$('#avlogfilter').focus();else if(tab==='keyhole')$('#kh-logfilter').focus();else if(tab==='maya')$('#mayalogfilter').focus();else if(tab==='chat')$('#csearch').focus();else{setTab('models');$('#msearch').focus()}
    return;
  }
  if(!typing&&(e.key==='h'||e.key==='H')){setTab('home');return;}
  if(!typing&&/^[0-9]$/.test(e.key)){const i=e.key==='0'?TABS.indexOf('settings'):Number(e.key)-1;if(TABS[i]&&tabKey(i)===e.key)setTab(TABS[i]);}
});

/* ==== feature:launch-knobs ==== */
// llama.cpp launch knobs (Advanced group in the launch dialog), slot save/restore, template
// preview and config export. Backend: launch_knobs.py (/api/launch-knobs/*).
let LK_CAPS=null,LK_TIMER=null,LK_SEQ=0;
async function lkLoadCaps(){
  if(LK_CAPS)return LK_CAPS;
  try{LK_CAPS=await api('/api/launch-knobs/caps')}catch(e){LK_CAPS={supported:{},spec_types:[],chat_templates:[],tools:[]}}
  const opts=(sel,vals,keep)=>{const el=$(sel);if(!el)return;const first=el.options[0]?el.options[0].outerHTML:'';
    el.innerHTML=(keep?first:'')+(vals||[]).map(v=>'<option value="'+esc(v)+'">'+esc(v)+'</option>').join('')};
  opts('#lk-spec_type',(LK_CAPS.spec_types||[]).filter(v=>v!=='none').concat((LK_CAPS.spec_types||[]).includes('none')?['none']:[]),true);
  opts('#lk-ctk_draft',LK_CAPS.draft_kv_types,true);opts('#lk-ctv_draft',LK_CAPS.draft_kv_types,true);
  opts('#lk-reasoning',LK_CAPS.reasoning,true);opts('#lk-reasoning_format',LK_CAPS.reasoning_formats,true);
  opts('#lk-reasoning_effort',LK_CAPS.reasoning_efforts,true);opts('#lk-chat_template',LK_CAPS.chat_templates,true);
  $('#lk-toollist').innerHTML=['all'].concat(LK_CAPS.tools||[]).map(v=>'<option value="'+esc(v)+'">').join('');
  const sup=LK_CAPS.supported||{};
  $$('#lk-adv [data-lk]').forEach(el=>{
    const ok=sup[el.dataset.lk]!==false;el.disabled=!ok;
    const f=el.closest('.field');if(f&&el.type!=='checkbox')f.title=ok?'':'not supported by this llama-server build';
    if(el.type==='checkbox'){const l=el.closest('label');if(l){l.title=ok?'':'not supported by this llama-server build';l.style.opacity=ok?'':'.45'}}
  });
  return LK_CAPS;
}
function lkCollect(){
  const k={};
  $$('#lk-adv [data-lk]').forEach(el=>{
    if(el.disabled)return;
    if(el.type==='checkbox'){if(el.checked)k[el.dataset.lk]=true;return}
    const v=String(el.value||'').trim();if(v==='')return;
    k[el.dataset.lk]=el.type==='number'?Number(v):v;
  });
  return k;
}
function lkApply(k){
  k=k||{};
  $$('#lk-adv [data-lk]').forEach(el=>{
    const v=k[el.dataset.lk];
    if(el.type==='checkbox')el.checked=!!v;
    else{
      if(el.tagName==='SELECT'&&v!=null&&v!==''&&![...el.options].some(o=>o.value===String(v)))
        el.insertAdjacentHTML('beforeend','<option value="'+esc(v)+'">'+esc(v)+'</option>');
      el.value=v==null?'':String(v);
    }
  });
  const n=Object.keys(lkCollect()).length;$('#lk-count').textContent=n?n+' set':'';
}
const _lkGetForm=getLaunchForm;
getLaunchForm=function(){const f=_lkGetForm();f.knobs=lkCollect();return f};
const _lkApplyForm=applyLaunchForm;
applyLaunchForm=function(p){_lkApplyForm(p);lkApply((p&&p.knobs)||{});lkLoadCaps().then(()=>{lkApply((p&&p.knobs)||{});lkSched()})};
function lkSched(){if(LK_TIMER)clearTimeout(LK_TIMER);LK_TIMER=setTimeout(lkCheck,250)}
async function lkCheck(){
  if(!LD_MODEL)return;
  const f=getLaunchForm(),seq=++LK_SEQ;
  $('#lk-count').textContent=Object.keys(f.knobs).length?Object.keys(f.knobs).length+' set':'';
  try{
    const r=await post('/api/launch-knobs/preview',{model:f.model,draft:f.draft,knobs:f.knobs});
    if(seq!==LK_SEQ)return;
    const out=[];
    if(r.error)out.push('<span class="tag err">'+esc(r.error)+'</span>');
    (r.warnings||[]).forEach(w=>out.push('<span class="tag warn">'+esc(w)+'</span>'));
    const pk=(r.propose&&r.propose.knobs)||{};
    const pend=Object.keys(pk).filter(k=>String(f.knobs[k]||'')!==String(pk[k]));
    if(pend.length){
      (r.propose.notes||[]).forEach(n=>out.push('<span class="tag acc">Suggested: '+esc(n)+'</span>'));
      out.push('<button type="button" class="btn xs" id="lk-apply-prop" data-prop="'+esc(JSON.stringify(pk))+'">Apply suggestion</button>');
    }
    $('#lk-notes').innerHTML=out.join('');
  }catch(e){if(seq===LK_SEQ)$('#lk-notes').innerHTML='<span class="tag err">'+esc(e.message)+'</span>'}
}
$('#lk-adv').addEventListener('input',lkSched);
$('#lk-adv').addEventListener('toggle',()=>{if($('#lk-adv').open){lkLoadCaps();lkSched()}});
$('#lk-notes').addEventListener('click',e=>{
  const b=e.target.closest('#lk-apply-prop');if(!b)return;
  let pk={};try{pk=JSON.parse(b.dataset.prop)}catch(_){}
  lkApply(Object.assign(lkCollect(),pk));schedLaunchPreview();lkSched();
});
function lkDialog(){
  let d=$('#lkdlg');if(d)return d;
  document.body.insertAdjacentHTML('beforeend',
    '<dialog id="lkdlg" closedby="any" style="max-width:min(820px,96vw);width:820px">'
    +'<div class="dlg-hd"><div><div class="dlg-eyebrow">llama.cpp</div><h2 id="lkdlg-title">Export</h2></div>'
    +'<button class="icon" data-close="lkdlg" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"/></svg></button></div>'
    +'<div class="dlg-bd"><div class="kvs" id="lkdlg-opts" style="margin-bottom:8px"></div>'
    +'<pre class="cmdbox" id="lkdlg-text" style="white-space:pre-wrap;max-height:60vh;overflow:auto"></pre></div>'
    +'<div class="dlg-ft"><button type="button" class="btn" id="lkdlg-copy">Copy</button>'
    +'<button type="button" class="btn" id="lkdlg-dl">Download</button>'
    +'<button type="button" class="btn primary" data-close="lkdlg">Close</button></div></dialog>');
  d=$('#lkdlg');
  $('#lkdlg-copy').addEventListener('click',()=>copy($('#lkdlg-text').textContent,$('#lkdlg-title').textContent));
  $('#lkdlg-dl').addEventListener('click',()=>{
    const fn=d.dataset.filename||'export.txt';
    const url=URL.createObjectURL(new Blob([$('#lkdlg-text').textContent],{type:'text/plain'}));
    const a=document.createElement('a');a.href=url;a.download=fn;document.body.appendChild(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  });
  return d;
}
function lkShow(title,text,filename,optsHtml){
  const d=lkDialog();
  $('#lkdlg-title').textContent=title;$('#lkdlg-text').textContent=text||'';
  $('#lkdlg-opts').innerHTML=optsHtml||'';d.dataset.filename=filename||'';
  $('#lkdlg-dl').classList.toggle('hide',!filename);
  if(!d.open)d.showModal();
}
const LK_FMT={sh:'bash script',systemd:'systemd --user unit',docker:'docker run',ini:'--models-preset INI section'};
async function lkExport(fmt,source,backend){
  backend=backend||localStorage.getItem('ic.lk.backend')||'rocm';
  const body={format:fmt,source:source,backend:backend};
  if(source==='form'){if(!LD_MODEL)return;body.form=getLaunchForm()}
  try{
    const r=await post('/api/launch-knobs/export',body);
    const opts=fmt==='docker'?'<span class="hint">Image:</span> <select id="lk-backend"><option value="rocm">server-rocm</option><option value="vulkan">server-vulkan</option></select>':'';
    lkShow('Export: '+LK_FMT[fmt],r.text,r.filename,opts);
    const sel=$('#lk-backend');
    if(sel){sel.value=backend;sel.onchange=()=>{localStorage.setItem('ic.lk.backend',sel.value);lkExport(fmt,source,sel.value)}}
  }catch(e){toast('Export failed: '+e.message,'err')}
}
$('#lk-exportpick').addEventListener('change',e=>{const f=e.target.value;e.target.value='';if(f)lkExport(f,'form')});
async function lkPreviewTemplate(){
  try{
    const r=await post('/api/launch-knobs/apply-template',{});
    lkShow('Chat template preview (running server)',r.prompt||'(empty prompt)','',
      '<span class="hint">Rendered by the running server for a sample 4-turn conversation; relaunch to see template changes.</span>');
  }catch(e){toast('Template preview failed: '+e.message,'err')}
}
$('#lk-tpl-preview').addEventListener('click',lkPreviewTemplate);
/* ---- llama.cpp tab: speculation/cache stats, slots and slot library ---- */
(function lkSlotsCard(){
  const grid=$('#t-server .grid4');if(!grid)return;
  grid.insertAdjacentHTML('afterend',
    '<div class="card" id="lk-slots-card"><div class="hd"><h2>Slots, cache &amp; export</h2><div class="meta">'
    +'<span class="tag mut" id="lk-spec-tag" title="Speculative decoding: draft tokens accepted / drafted (from /metrics)">draft accept: n/a</span>'
    +'<a class="btn xs hide" id="lk-webui" target="_blank" rel="noopener">Built-in web UI</a>'
    +'<button class="btn xs" id="lk-tpl-run">Preview template</button>'
    +'<select id="lk-run-export" aria-label="Export running config"><option value="">Export…</option>'
    +'<option value="sh">bash script</option><option value="systemd">systemd unit</option>'
    +'<option value="docker">docker run</option><option value="ini">preset INI</option></select>'
    +'<button class="btn xs" id="lk-slots-refresh">Refresh</button></div></div>'
    +'<div class="kvs" style="margin-bottom:8px"><span class="hint">Slot file name</span>'
    +'<input id="lk-slot-name" type="text" placeholder="e.g. repo-context" style="max-width:220px"></div>'
    +'<div id="lk-slots"><span class="hint">Start a llama.cpp server to manage its slots.</span></div>'
    +'<div class="hd" style="margin-top:10px"><h2 style="font-size:13px">Saved slot library</h2></div>'
    +'<div id="lk-lib"></div></div>');
  $('#lk-slots-refresh').addEventListener('click',()=>lkLoadSlots(true));
  $('#lk-tpl-run').addEventListener('click',lkPreviewTemplate);
  $('#lk-run-export').addEventListener('change',e=>{const v=e.target.value;e.target.value='';if(v)lkExport(v,'running')});
  $('#lk-slots-card').addEventListener('click',lkSlotClick);
  setInterval(()=>{if(tab==='server'&&!document.hidden)poll('lkslots',()=>lkLoadSlots(false))},6000);
})();
const lkSize=b=>b>=1073741824?(b/1073741824).toFixed(2)+' GB':b>=1048576?(b/1048576).toFixed(1)+' MB':Math.round((b||0)/1024)+' KB';
let LK_SLOTS=null;
async function lkLoadSlots(loud){
  let st;
  try{st=await api('/api/launch-knobs/stats')}catch(e){if(loud)toast(e.message,'err');return}
  const tag=$('#lk-spec-tag'),wl=$('#lk-webui');
  if(!st.running){$('#lk-slots').innerHTML='<span class="hint">Start a llama.cpp server to manage its slots.</span>';
    tag.textContent='draft accept: n/a';wl.classList.add('hide');lkRenderLib([],null);return}
  const sp=st.spec||{};
  tag.textContent=sp.accept_rate!=null?'draft accept '+sp.accept_rate+'% ('+n0(sp.accepted_tokens)+'/'+n0(sp.draft_tokens)+')':'draft accept: none yet';
  tag.className='tag '+(sp.accept_rate==null?'mut':sp.accept_rate>=60?'ok':sp.accept_rate>=35?'warn':'err');
  wl.classList.toggle('hide',!st.webui);wl.href=location.protocol+'//'+location.hostname+':'+st.port+'/';
  try{LK_SLOTS=await api('/api/launch-knobs/slots')}catch(e){if(loud)toast(e.message,'err');return}
  const d=LK_SLOTS,canSave=!!d.slot_dir;
  const mine=(d.library||[]).filter(x=>x.model===d.model);
  const restoreOpts=mine.map(x=>'<option value="'+esc(x.file)+'">'+esc(x.name)+'</option>').join('');
  $('#lk-slots').innerHTML=(canSave?'':'<p class="hint">This server has no --slot-save-path; set one under Advanced &gt; Cache and relaunch to save or restore.</p>')
    +'<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Slot</th><th>State</th><th>ctx</th><th></th></tr></thead><tbody>'
    +(d.slots||[]).map(s=>'<tr><td>#'+esc(s.id)+'</td><td>'+(s.busy?'<span class="tag warn">busy</span>':'<span class="tag mut">idle</span>')+'</td><td>'+n0(s.n_ctx)+'</td><td style="text-align:right;white-space:nowrap">'
      +'<button class="btn xs" data-lk-slot="save" data-id="'+esc(s.id)+'"'+(canSave?'':' disabled')+'>Save</button> '
      +'<select data-lk-restore-sel="'+esc(s.id)+'"'+(canSave&&mine.length?'':' disabled')+'>'+(restoreOpts||'<option value="">nothing saved for this model</option>')+'</select> '
      +'<button class="btn xs" data-lk-slot="restore" data-id="'+esc(s.id)+'"'+(canSave&&mine.length?'':' disabled')+'>Restore</button> '
      +'<button class="btn xs danger" data-lk-slot="erase" data-id="'+esc(s.id)+'">Erase</button></td></tr>').join('')
    +'</tbody></table></div>';
  lkRenderLib(d.library||[],d.model);
}
function lkRenderLib(items,model){
  $('#lk-lib').innerHTML=items.length?'<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Name</th><th>Model</th><th>Tokens</th><th>Size</th><th>Saved</th><th></th></tr></thead><tbody>'
    +items.map(x=>'<tr><td>'+esc(x.name)+'</td><td>'+esc(String(x.model||'').split('/').pop())+(model&&x.model!==model?' <span class="tag mut">other model</span>':'')+'</td><td>'+n0(x.n_tokens)+'</td><td>'+lkSize(x.size)
      +'</td><td>'+esc(new Date((x.date||0)*1000).toLocaleString())+'</td><td style="text-align:right"><button class="btn xs danger" data-lk-del="'+esc(x.file)+'">Delete</button></td></tr>').join('')
    +'</tbody></table></div>':'<span class="hint">No saved slots yet.</span>';
}
async function lkSlotClick(e){
  const del=e.target.closest('[data-lk-del]');
  if(del){
    if(!await confirmDlg('Delete saved slot','Delete <b>'+esc(del.dataset.lkDel)+'</b> from disk?','Delete',true))return;
    try{await api('/api/launch-knobs/slots/library/'+encodeURIComponent(del.dataset.lkDel),{method:'DELETE'});lkLoadSlots(true)}
    catch(err){toast('Delete failed: '+err.message,'err')}
    return;
  }
  const b=e.target.closest('[data-lk-slot]');if(!b)return;
  const id=b.dataset.id,act=b.dataset.lkSlot;let filename='';
  if(act==='save'){
    filename=($('#lk-slot-name').value||'').trim()||('slot'+id+'-'+new Date().toISOString().slice(0,16).replace(/[:T]/g,'-'));
  }else if(act==='restore'){
    const sel=$('[data-lk-restore-sel="'+id+'"]');filename=sel?sel.value:'';
    if(!filename)return;
  }else if(!await confirmDlg('Erase slot','Erase the KV cache of slot #'+esc(id)+'?','Erase',true))return;
  b.disabled=true;
  try{
    const r=await post('/api/launch-knobs/slots/'+encodeURIComponent(id),{action:act,filename:filename});
    toast(act==='save'?'Saved slot #'+id+' ('+n0(r.n_saved)+' tokens)':act==='restore'?'Restored '+n0(r.n_restored)+' tokens into slot #'+id:'Erased slot #'+id,'ok');
    lkLoadSlots(false);
  }catch(err){toast('Slot '+act+' failed: '+err.message,'err')}
  finally{b.disabled=false}
}
/* ==== end feature:launch-knobs ==== */

/* ==== feature:router ==== */
// F3 router mode: one llama-server (--models-preset) serving the whole library.
const RT={st:null,filled:false,es:null,ssePort:null,sseFailed:false,timer:null,tick:0,debounce:null,ini:''};
function rtRunning(){return !!(RT.st&&RT.st.running)}
function rtFillCfg(c){
  $('#rt-on').checked=!!c.enabled;$('#rt-max').value=c.models_max;
  $('#rt-margin').value=String(c.memory_margin_mb);$('#rt-stopto').value=c.stop_timeout;
  $('#rt-autoload').checked=!!c.autoload;
}
function rtCfgBody(){
  return {models_max:Math.max(0,Number($('#rt-max').value)||0),memory_margin_mb:($('#rt-margin').value.trim()||'auto'),
    autoload:$('#rt-autoload').checked,stop_timeout:Math.max(0,Number($('#rt-stopto').value)||0)};
}
const RT_TONE={loaded:'ok',loading:'warn',sleeping:'acc',downloading:'warn',unloaded:'mut'};
function rtDraw(){
  const s=RT.st||{},c=s.cfg||{},caps=s.caps||{};
  const chip=$('#rt-chip');
  chip.textContent=s.running?('running · :'+s.port):(c.enabled?'on · not started':'off');
  chip.className='tag '+(s.running?'ok':(c.enabled?'warn':'mut'));
  $('#rt-start').textContent=s.running?'Restart router':'Start router';
  $('#rt-start').classList.toggle('hide',!c.enabled&&!s.running);
  const ms=s.models||[];
  let h='';
  if(caps.exists!==false&&caps.router===false)h+='<span class="tag err">this llama-server build has no router mode: update llama.cpp in Settings</span>';
  if(!s.running){
    if(c.enabled)h+='<span class="hint">Router not running. <b>Start router</b>, or press <b>Load</b> on a library model to start it with that model.</span>';
  }else if(!ms.length){
    h+='<span class="hint">Router is starting or lists no models yet…</span>';
  }else{
    h+=ms.map(m=>{
      const st=m.failed?'failed':m.state,tone=m.failed?'err':(RT_TONE[m.state]||'mut');
      const busy=m.state==='loading';
      return '<div class="rt-row" data-id="'+esc(m.id)+'" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;width:100%;padding:4px 0">'
        +'<b style="flex:1;min-width:12rem;overflow-wrap:anywhere">'+esc(m.id)+'</b>'
        +'<span class="tag '+tone+'">'+esc(st)+(m.progress!=null?' '+Math.round(100*m.progress)+'%':'')+(m.failed&&m.exit_code!=null?' (exit '+esc(m.exit_code)+')':'')+'</span>'
        +(s.chat_model===m.id?'<span class="tag acc" title="Panel chat, benchmark and eval route here">chat</span>':'<button class="btn xs" data-rt-act="select">Use for chat</button>')
        +(m.state==='loaded'||m.state==='sleeping'
          ?'<button class="btn xs" data-rt-act="unload">Unload</button>'
          :'<button class="btn xs primary" data-rt-act="load"'+(busy?' disabled':'')+'>'+(busy?'Loading…':'Load')+'</button>')
        +'</div>';
    }).join('');
  }
  $('#rt-models').innerHTML=h;
  rtRelabel();
}
function rtRelabel(){
  $$('#modellist [data-act="start"]').forEach(b=>{
    if(rtRunning()){if(!b.dataset.rtOrig)b.dataset.rtOrig=b.textContent;b.textContent='Load in router';b.title='Load into the running router (no restart)'}
    else if(b.dataset.rtOrig){b.textContent=b.dataset.rtOrig;delete b.dataset.rtOrig;b.removeAttribute('title')}
  });
}
function rtSse(){
  const s=RT.st||{};
  if(!s.running||RT.ssePort!==s.port){
    if(RT.es){RT.es.close();RT.es=null}
    if(!s.running){RT.ssePort=null;RT.sseFailed=false;return}
  }
  if(RT.es||RT.sseFailed||typeof EventSource==='undefined')return;
  RT.ssePort=s.port;
  const es=new EventSource('/api/router/events');RT.es=es;
  const bump=()=>{clearTimeout(RT.debounce);RT.debounce=setTimeout(()=>poll('router',rtLoad),250)};
  es.onmessage=bump;
  es.addEventListener('unavailable',()=>{RT.sseFailed=true;es.close();if(RT.es===es)RT.es=null});
  es.onerror=()=>{RT.sseFailed=true;es.close();if(RT.es===es)RT.es=null};   // fall back to 3s polling
}
async function rtLoad(){
  try{
    RT.st=await api('/api/router/state');
    if(!RT.filled){rtFillCfg(RT.st.cfg||{});RT.filled=true}
    rtDraw();rtSse();
  }catch(e){}
}
async function rtPreset(){const r=await api('/api/router/preset');RT.ini=r.ini||'';return r}
function rtInit(){
  new MutationObserver(rtRelabel).observe($('#modellist'),{childList:true});
  // Library "Load" becomes a router load while the router runs (capture beats the row handler).
  $('#modellist').addEventListener('click',async e=>{
    const b=e.target.closest('[data-act="start"]');
    if(!b||!rtRunning())return;
    e.stopPropagation();e.preventDefault();
    const row=b.closest('.mrow');if(!row)return;
    b.disabled=true;b.textContent='Loading…';
    try{const r=await post('/api/router/load',{model:row.dataset.path});toast('Router loaded '+r.model,'ok')}
    catch(err){toast('Router load failed: '+err.message,'err',12000)}
    b.disabled=false;b.textContent='Load in router';rtLoad();
  },true);
  $('#rt-on').addEventListener('change',async e=>{
    const on=e.target.checked;
    try{
      await post('/api/router/config',{enabled:on});
      toast(on?'Router mode on: Load and Start router now start one llama-server that serves the whole library'
        :(rtRunning()?'Router mode off: the running router stays up until you stop it':'Router mode off'),'ok',5000);
    }catch(err){e.target.checked=!on;toast('Save failed: '+err.message,'err')}
    rtLoad();
  });
  $('#rt-save').addEventListener('click',async()=>{
    try{await post('/api/router/config',rtCfgBody());RT.filled=false;toast('Router settings saved'+(rtRunning()?' (restart the router to apply)':''),'ok')}
    catch(err){toast('Save failed: '+err.message,'err')}
    rtLoad();
  });
  $('#rt-suggest').addEventListener('click',async()=>{
    try{
      const r=await api('/api/router/suggest');
      $('#rt-max').value=r.suggested;
      $('#rt-suggest-out').textContent=r.models.length
        ?('suggested '+r.suggested+': '+r.models.filter(m=>m.fits).map(m=>m.id+' '+n0(m.vram_mb)+' MB').join(' + ')+' of '+n0(r.usable_mb)+' MB usable')
        :'no launch history yet: suggested 1';
      toast('Suggested models max: '+r.suggested+' (press Save settings to keep it)','info',5000);
    }catch(err){toast('Suggestion failed: '+err.message,'err')}
  });
  $('#rt-start').addEventListener('click',async()=>{
    if(rtRunning()&&!await confirmDlg('Restart router','Restart the router? Loaded models are unloaded and in-flight requests are interrupted.','Restart',true))return;
    const b=$('#rt-start');b.disabled=true;
    try{await withConflictRetry(()=>post('/api/router/start',{}));toast('Router starting…','ok')}
    catch(err){if(!err.cancelled)toast('Router start failed: '+err.message,'err',12000)}
    b.disabled=false;pollStatus(true);rtLoad();
  });
  $('#rt-preview').addEventListener('click',async()=>{
    const box=$('#rt-ini');
    if(!box.classList.contains('hide')){box.classList.add('hide');return}
    try{await rtPreset();box.textContent=RT.ini;box.classList.remove('hide')}
    catch(err){toast('Preview failed: '+err.message,'err')}
  });
  $('#rt-copy').addEventListener('click',async()=>{
    try{if(!RT.ini)await rtPreset();copy(RT.ini,'Preset INI')}catch(err){toast('Copy failed: '+err.message,'err')}
  });
  $('#rt-write').addEventListener('click',async()=>{
    try{const r=await post('/api/router/preset',{});RT.ini=r.ini||RT.ini;toast('Wrote '+r.path,'ok')}
    catch(err){toast('Write failed: '+err.message,'err')}
  });
  $('#rt-models').addEventListener('click',async e=>{
    const b=e.target.closest('[data-rt-act]');if(!b)return;
    const id=b.closest('.rt-row').dataset.id,act=b.dataset.rtAct;
    b.disabled=true;
    try{
      if(act==='select'){await post('/api/router/select',{model:id});toast('Chat now routes to '+id,'ok')}
      else{const r=await post('/api/router/'+act,{model:id});toast((act==='load'?'Loaded ':'Unloaded ')+r.model,'ok')}
    }catch(err){toast('Router '+act+' failed: '+err.message,'err',12000)}
    b.disabled=false;rtLoad();pollStatus(true);
  });
  rtLoad();
  RT.timer=setInterval(()=>{
    if(document.hidden)return;
    const onTab=(typeof tab!=='undefined'&&tab==='server');
    if(!onTab&&!rtRunning()&&(RT.tick++%10))return;     // idle: check every 30s
    if(RT.es&&(RT.tick++%5))return;                        // live via SSE: light refresh only
    poll('router',rtLoad);
  },3000);
}
/* ==== end feature:router ==== */
/* ==== feature:lastgood ==== */
// Last-good badges + relaunch, crash-toast relaunch, A/B compare job, regression-check
// offer, HF fit-ranked quants, and the Notifications settings card.
let LG={by_model:{},entries:[],offer:null,job:null,build_id:'',config:{}},LG_JOB=null,LG_JOB_PREV=null,LG_OFFER_SHOWN=null,AB_SRC=null,HFR_TOKEN=0,NT=null;
const lgName=p=>String(p||'').split('/').pop().replace(/\.gguf$/i,'');
const lgUrl=(m,tail)=>'/api/lastgood/'+encodeURIComponent(m)+(tail||'');
function lgHas(model){return !!(model&&LG.by_model&&LG.by_model[model])}
async function lgLoad(){
  try{LG=await api('/api/lastgood')}catch(e){return}
  $('#lg-build').textContent='build '+(LG.build_id||'unknown');
  $('#lg-autoreg').checked=!!(LG.config&&LG.config.auto_regress_check);
  lgPaintList();lgPaintRegress();lgDecorateModels(true);lgOffer();
  if(LG.job)lgPaintJob(LG.job);
}
async function lgLaunch(model){
  try{await post(lgUrl(model,'/launch'),{});toast('Launching last-good config · '+lgName(model),'ok');pollStatus(true)}
  catch(e){toast('Last-good launch failed: '+e.message,'err')}
}
function lgCrashActions(model){return lgHas(model)?[{label:'Relaunch last-good',run:()=>lgLaunch(model)}]:[]}
function lgPaintList(){
  const es=LG.entries||[];
  if(!es.length){$('#lg-list').innerHTML='<div class="empty"><b>No last-good configs yet</b>Load a model and run a benchmark: a clean run is saved here per model and build.</div>';return}
  $('#lg-list').innerHTML='<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Model</th><th>Engine</th><th>Build</th><th>Decode</th><th>Prefill</th><th>When</th><th></th></tr></thead><tbody>'
    +es.map(e=>{const b=e.bench||{};const cur=e.build_id===LG.build_id;
      return '<tr><td><b title="'+esc(e.model)+'">'+esc(lgName(e.model))+'</b></td><td><span class="tag mut">'+esc(e.engine)+'</span></td>'
        +'<td><span class="tag '+(cur||e.engine!=='llama'?'ok':'warn')+'">'+esc(e.build_id)+'</span></td>'
        +'<td>'+(b.tok_s!=null?esc(b.tok_s)+' tok/s':'—')+'</td><td>'+(b.prefill_long_tps!=null?esc(b.prefill_long_tps):(b.prompt_s!=null?esc(b.prompt_s):'—'))+'</td>'
        +'<td class="hint">'+esc(ago(e.ts))+'</td>'
        +'<td style="white-space:nowrap"><button class="btn xs" data-lgl="'+esc(e.model)+'" data-eng="'+esc(e.engine)+'">Launch</button> '
        +'<button class="btn xs danger" data-lgd="'+esc(e.model)+'" data-build="'+esc(e.build_id)+'">Del</button></td></tr>'}).join('')
    +'</tbody></table></div>';
}
$('#lg-list').addEventListener('click',async e=>{
  const l=e.target.closest('[data-lgl]');
  if(l){if(l.dataset.eng==='avalon'){try{await post(lgUrl(l.dataset.lgl,'/launch?engine=avalon'),{});toast('Launching Avalon last-good','ok')}catch(x){toast('Launch failed: '+x.message,'err')}}else lgLaunch(l.dataset.lgl);return}
  const d=e.target.closest('[data-lgd]');if(!d)return;
  if(!await confirmDlg('Forget last-good','Forget the last-good config for <b>'+esc(lgName(d.dataset.lgd))+'</b> on build <code>'+esc(d.dataset.build)+'</code>?','Forget',true))return;
  try{await api(lgUrl(d.dataset.lgd,'?build='+encodeURIComponent(d.dataset.build)),{method:'DELETE'});lgLoad()}catch(x){toast('Delete failed: '+x.message,'err')}
});
$('#lg-autoreg').addEventListener('change',async e=>{
  try{await post('/api/lastgood/config',{auto_regress_check:e.target.checked});toast('Regression check '+(e.target.checked?'on':'off'),'ok',1800)}
  catch(x){toast('Save failed: '+x.message,'err');e.target.checked=!e.target.checked}
});
// model rows: badge + action, added after every renderModels() without touching modelRow()
function lgDecorateModels(force){
  $$('#modellist .mrow[data-path]').forEach(row=>{
    if(force){row.querySelectorAll('.lgx').forEach(x=>x.remove());delete row.dataset.lg}
    if(row.dataset.lg)return;row.dataset.lg='1';
    const m=LG.by_model&&LG.by_model[row.dataset.path];if(!m)return;
    const tags=row.querySelector('.tags'),acts=row.querySelector('.acts');
    if(tags)tags.insertAdjacentHTML('beforeend','<span class="tag '+(m.current_build||m.engine!=='llama'?'ok':'warn')+' lgx" title="Last-good on build '+esc(m.build_id)+(m.tok_s?' · '+esc(m.tok_s)+' tok/s':'')+'">last good'+(m.current_build||m.engine!=='llama'?'':' · old build')+'</span>');
    const menu=row.querySelector('.rowmenu-pop');   // the row's ⋯ menu keeps the actions column narrow
    if((menu||acts)&&m.engine==='llama')(menu||acts).insertAdjacentHTML('afterbegin','<button class="btn xs lgx" data-lg-launch title="Relaunch the last-good config for this model">Launch last-good</button>');
  });
}
new MutationObserver(()=>lgDecorateModels(false)).observe($('#modellist'),{childList:true});
$('#modellist').addEventListener('click',e=>{const b=e.target.closest('[data-lg-launch]');if(!b)return;e.stopPropagation();lgLaunch(b.closest('.mrow').dataset.path)});
// regression offer (never automatic)
function lgOffer(){
  const o=LG.offer;if(!o||LG_OFFER_SHOWN===o.ts)return;LG_OFFER_SHOWN=o.ts;
  toast('llama.cpp build changed ('+o.old+' → '+o.new+'). Re-bench the last-good configs of '+(o.models||[]).length+' recent model(s)?','warn',0,
    {sticky:true,actions:[{label:'Re-bench',run:lgRegress},{label:'Dismiss',run:()=>post('/api/lastgood/regress/dismiss',{}).then(lgLoad).catch(()=>{})}]});
}
async function lgRegress(){
  if(!await confirmDlg('Regression check','This stops the running llama-server, relaunches each last-good config on the new build, benchmarks it and then restores the original config.','Re-bench'))return;
  try{const j=await post('/api/lastgood/regress/start',{});lgPaintJob(j);drawJobs();toast('Regression check started','ok')}
  catch(e){toast('Regression check failed to start: '+e.message,'err')}
}
function lgPaintRegress(){
  const r=LG.last_regress;if(!r||!r.rows){$('#lg-regress').innerHTML='';return}
  $('#lg-regress').innerHTML='<div class="hint" style="margin-bottom:4px">Last regression check · build '+esc(r.build)+' · '+esc(ago(r.ts))+'</div>'
    +'<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Model</th><th>Was</th><th>Decode</th><th>Prefill</th><th></th></tr></thead><tbody>'
    +r.rows.map(x=>{const mt=k=>{const m=(x.metrics||[]).find(y=>y.metric===k);return m&&m.new!=null?esc(m.old)+' → '+esc(m.new)+(m.drop_pct!=null?' ('+(m.drop_pct>0?'-':'+')+esc(Math.abs(m.drop_pct))+'%)':''):'—'};
      return '<tr><td><b>'+esc(lgName(x.model))+'</b></td><td><span class="tag mut">'+esc(x.old_build)+'</span></td><td>'+mt('decode')+'</td><td>'+mt('prefill')+'</td>'
        +'<td>'+(x.error?'<span class="tag err" title="'+esc(x.error)+'">failed</span>':x.flagged?'<span class="tag err">regression</span>':'<span class="tag ok">ok</span>')+'</td></tr>'}).join('')
    +'</tbody></table></div>';
}
// A/B
function abOpts(){
  const s=AB_SRC||{},o=[];
  if(s.current&&s.current.running)o.push(['current','Current launch · '+lgName(s.current.model)]);
  (s.lastgood||[]).forEach(x=>o.push(['lastgood:'+x.key,'Last-good · '+x.label]));
  (s.profiles||[]).forEach(x=>o.push(['profile:'+x.model,'Profile · '+x.name]));
  (s.checkpoints||[]).forEach(x=>o.push(['checkpoint:'+x.id,'Checkpoint · '+(x.label||x.id)+' · '+lgName(x.model)]));
  return o;
}
async function abLoadSources(){
  try{AB_SRC=await api('/api/abtest/sources')}catch(e){return}
  const o=abOpts();
  ['#ab-a','#ab-b'].forEach((id,i)=>{const sel=$(id),cur=sel.value;
    sel.innerHTML=o.length?o.map(x=>'<option value="'+esc(x[0])+'">'+esc(x[1])+'</option>').join(''):'<option value="">no configs: launch a model first</option>';
    if(cur&&o.some(x=>x[0]===cur))sel.value=cur;else if(o[i])sel.value=o[i][0];});
}
function abSpec(v){
  if(v==='current')return {source:'current'};
  const i=v.indexOf(':'),k=v.slice(0,i),r=v.slice(i+1);
  if(k==='lastgood')return {source:'lastgood',key:r};
  if(k==='profile')return {source:'profile',model:r};
  if(k==='checkpoint')return {source:'checkpoint',id:r};
  return {source:''};
}
$('#ab-reload').addEventListener('click',abLoadSources);
$('#ab-start').addEventListener('click',async()=>{
  const a=$('#ab-a').value,b=$('#ab-b').value;
  if(!a||!b)return toast('Pick two configs','warn');
  if(a===b&&!await confirmDlg('Same config twice','A and B are the same config. Run anyway (useful to measure noise)?','Run'))return;
  if(!await confirmDlg('Run A/B compare','The running llama-server is stopped, each config is launched and benchmarked in turn, and then the original config is restored.','Run A/B'))return;
  try{const j=await post('/api/abtest/start',{a:abSpec(a),b:abSpec(b),runs:Number($('#ab-runs').value)||3,prefill_tokens:Number($('#ab-prefill').value)||0});
    lgPaintJob(j);drawJobs();toast('A/B compare started','ok')}
  catch(e){toast('A/B failed to start: '+e.message,'err')}
});
$('#ab-cancel').addEventListener('click',async()=>{try{await post('/api/abtest/cancel',{});toast('Cancel requested: finishing the current step, then restoring','warn')}catch(e){toast(e.message,'err')}});
function abCell(s,ms){if(!s)return '—';const f=v=>ms?n0(Math.round(v)):(Math.abs(v)<10?Number(v).toFixed(2):Number(v).toFixed(1));
  return '<b>'+f(s.median)+'</b> <span class="hint">'+f(s.min)+'–'+f(s.max)+'</span>'}
function abPaintResult(res){
  if(!res||!res.rows){return}
  const side=x=>x?(x.error?'<span class="tag err" title="'+esc(x.error)+'">'+esc(x.label)+': '+esc(x.error.slice(0,80))+'</span>':'<span class="tag mut">'+esc(x.label)+(x.build_id?' · '+esc(x.build_id):'')+'</span>'):'';
  $('#ab-table').innerHTML='<div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:6px">'+side(res.a)+side(res.b)
    +(res.restore&&res.restore.error?'<span class="tag warn">restore: '+esc(res.restore.error)+'</span>':'')+'</div>'
    +'<div class="tbl-wrap"><table class="tbl"><thead><tr><th>Metric</th><th>A median (range)</th><th>B median (range)</th><th>B vs A</th><th>Verdict</th></tr></thead><tbody>'
    +res.rows.map(r=>{const pct=r.metric==='draft_accept'?false:true;const ms=r.metric==='ttft_ms'||r.metric==='vram_peak_mb';
      const v=r.within_noise==null?'<span class="hint">n/a</span>':r.within_noise?'<span class="tag mut">within noise</span>':'<span class="tag ok">'+esc(r.better)+' better</span>';
      return '<tr><td>'+esc(r.label)+(r.higher_is_better?'':' <span class="hint">(lower is better)</span>')+'</td><td>'+abCell(r.a,ms)+'</td><td>'+abCell(r.b,ms)+'</td>'
        +'<td>'+(pct&&r.delta_pct!=null?(r.delta_pct>0?'+':'')+esc(r.delta_pct)+'%':'—')+'</td><td>'+v+'</td></tr>'}).join('')
    +'</tbody></table></div><div class="hint" style="margin-top:4px">'+esc(res.runs)+' run(s) per config · prefill probe '+esc(res.prefill_tokens)+' tokens</div>';
}
function lgPaintJob(j){
  LG_JOB=j;const run=j&&j.state==='running';
  $('#ab-start').disabled=run;$('#ab-cancel').classList.toggle('hide',!run);
  $('#ab-progress').textContent=j&&j.state&&j.state!=='idle'?((j.kind==='regress'?'Regression check':'A/B')+' · '+(j.stage||j.state)+(j.error?' · '+j.error:'')):'';
  if(j&&j.kind==='ab'&&j.result)abPaintResult(j.result);
}
function lgJobPill(){const j=LG_JOB;return j&&j.state==='running'?{t:'server',txt:(j.kind==='regress'?'regress check':'A/B')+' '+(j.stage||'')}:null}
async function lgPollJob(){
  let j;try{j=await api('/api/abtest/status')}catch(e){return}
  const prev=LG_JOB_PREV;LG_JOB_PREV=j.state;lgPaintJob(j);
  if(prev==='running'&&j.state!=='running'){
    toast((j.kind==='regress'?'Regression check ':'A/B compare ')+j.state+(j.error?': '+j.error:''),j.state==='done'?'ok':'warn',6000);
    lgLoad();abLoadSources();pollStatus(true);
  }
}
// HF tab: fit labels, recommended star and grouped shards, added after every hfFiles() render
function hfrControls(){
  if($('#hfr-goal'))return;
  const meta=$('#hffilesbox .hd .meta');if(!meta)return;
  meta.insertAdjacentHTML('afterbegin','<select id="hfr-goal" aria-label="Recommend for"><option value="quality">★ quality</option><option value="speed">★ speed</option><option value="long_context">★ long context</option></select>'
    +'<input id="hfr-ctx" type="number" min="512" step="1024" style="width:96px" title="Context used for the fit estimate" aria-label="Fit context">'
    +'<span class="tag mut" id="hfr-chip"></span>');
  $('#hfr-ctx').value=DEF_CTX||8192;
  $('#hfr-goal').addEventListener('change',()=>hfRank());
  $('#hfr-ctx').addEventListener('change',()=>hfRank());
}
async function hfRank(){
  const box=$('#hffiles');if(!box||!HFREPO||!box.querySelector('input[type=checkbox]'))return;
  hfrControls();
  const tok=++HFR_TOKEN,repo=HFREPO,goal=($('#hfr-goal')||{}).value||'quality',ctx=Number(($('#hfr-ctx')||{}).value)||0;
  if($('#hfr-chip'))$('#hfr-chip').textContent='ranking…';
  let r;try{r=await api('/api/hf/rank?repo='+encodeURIComponent(repo)+'&goal='+goal+'&ctx='+ctx)}
  catch(e){if($('#hfr-chip'))$('#hfr-chip').textContent='fit unknown';return}
  if(tok!==HFR_TOKEN||repo!==HFREPO)return;
  if($('#hfr-chip')){$('#hfr-chip').textContent=n0(r.ctx)+' ctx'+(r.moe?' · MoE':'');$('#hfr-chip').title='Architecture from '+r.meta_source}
  box.querySelectorAll('.hfx').forEach(x=>x.remove());
  box.querySelectorAll('label.frow').forEach(l=>{l.style.display=''});
  box.querySelectorAll('label.frow').forEach(l=>{
    const inp=l.querySelector('input[type=checkbox]');if(!inp)return;
    const f=r.files[inp.value];if(!f)return;
    [...l.querySelectorAll('.tag')].forEach(t=>{if(/^(fits VRAM|large)$/.test(t.textContent))t.remove()});
    if(!f.head){l.style.display='none';return}
    const tone=f.fit==='vram'?'ok':f.fit==='hybrid'?'warn':'err';
    let h='';
    if(f.recommended&&f.recommended.includes(goal))h+='<span class="tag acc hfx" title="Recommended for '+esc(goal.replace('_',' '))+'">★ recommended</span>';
    if(f.fit)h+='<span class="tag '+tone+' hfx" title="'+(f.est_vram_mb?'~'+n0(f.est_vram_mb)+' MB VRAM at '+n0(r.ctx)+' ctx':'')+(f.fits_128k?' · fits at 128k':'')+'">'+esc(f.label)+'</span>';
    if(f.shards>1)h+='<span class="tag mut hfx" title="Selecting this pulls every shard">'+f.shards+' shards · '+gib(f.group_size)+(f.complete?'':' · incomplete')+'</span>';
    const p=l.querySelector('.p');if(p)p.insertAdjacentHTML('afterend',h);else l.insertAdjacentHTML('beforeend',h);
    inp.dataset.hfgroup=f.group;
  });
  box.querySelectorAll('label.frow input[type=checkbox]').forEach(i=>{const f=r.files[i.value];if(f)i.dataset.hfgroup=f.group});
}
$('#hffiles').addEventListener('change',e=>{
  const i=e.target;if(!i.dataset||!i.dataset.hfgroup)return;
  $$('#hffiles input[type=checkbox]').forEach(x=>{if(x!==i&&x.dataset.hfgroup===i.dataset.hfgroup)x.checked=i.checked});
  totsize();
});
new MutationObserver(()=>{if($('#hffiles').querySelector('label.frow:not([data-hfr])')){$$('#hffiles label.frow').forEach(l=>l.dataset.hfr='1');hfRank()}}).observe($('#hffiles'),{childList:true});
// Notifications card (Settings)
async function ntLoad(){
  try{NT=await api('/api/notify')}catch(e){return}
  $('#nt-tg-on').checked=!!NT.telegram.enabled;$('#nt-ntfy-on').checked=!!NT.ntfy.enabled;$('#nt-wh-on').checked=!!NT.webhook.enabled;
  $('#nt-tg-token').value='';$('#nt-tg-token').placeholder=NT.telegram.bot_token_set?'saved '+NT.telegram.bot_token:'bot token';
  $('#nt-tg-chat').value=NT.telegram.chat_id||'';
  $('#nt-ntfy-url').value=NT.ntfy.url||'';
  $('#nt-ntfy-topic').value='';$('#nt-ntfy-topic').placeholder=NT.ntfy.topic_set?'saved '+NT.ntfy.topic:'topic';
  $('#nt-wh-url').value='';$('#nt-wh-url').placeholder=NT.webhook.url_set?'saved '+NT.webhook.url:'https://example.com/hook';
  $('#nt-events').innerHTML=(NT.all_events||[]).map(ev=>'<label class="switch"><input type="checkbox" data-ntev="'+esc(ev)+'"'+((NT.events||[]).includes(ev)?' checked':'')+'><span class="track"></span><span class="hint">'+esc(ev.replace(/_/g,' '))+'</span></label>').join('');
  const on=['telegram','ntfy','webhook'].filter(b=>NT[b].enabled);
  $('#nt-chip').textContent=on.length?on.join(' + '):'off';
  const h=(NT.history||[])[0];
  $('#nt-last').textContent=h?'Last: '+h.event+' · '+ago(h.ts)+' · '+(h.results||[]).map(r=>r.backend+(r.ok?' ok':' failed')).join(', '):'';
}
function ntSecret(id){const v=$(id).value.trim();return v?v:undefined}
$('#nt-save').addEventListener('click',async()=>{
  const body={telegram:{enabled:$('#nt-tg-on').checked,chat_id:$('#nt-tg-chat').value.trim()},
    ntfy:{enabled:$('#nt-ntfy-on').checked,url:$('#nt-ntfy-url').value.trim()},
    webhook:{enabled:$('#nt-wh-on').checked},
    events:$$('#nt-events [data-ntev]').filter(i=>i.checked).map(i=>i.dataset.ntev)};
  const t=ntSecret('#nt-tg-token');if(t!==undefined)body.telegram.bot_token=t;
  const tp=ntSecret('#nt-ntfy-topic');if(tp!==undefined)body.ntfy.topic=tp;
  const w=ntSecret('#nt-wh-url');if(w!==undefined)body.webhook.url=w;
  try{await post('/api/notify',body);toast('Notification settings saved','ok',2000);ntLoad()}catch(e){toast('Save failed: '+e.message,'err')}
});
$('#nt-test').addEventListener('click',async()=>{
  const b=$('#nt-test');b.disabled=true;
  try{const r=await post('/api/notify/test',{});
    toast('Test: '+r.results.map(x=>x.backend+(x.ok?' ok':' failed ('+(x.error||'')+')')).join(', '),r.ok?'ok':'warn',7000)}
  catch(e){toast('Test failed: '+e.message,'err')}
  b.disabled=false;ntLoad();
});
function lgInit(){
  const nt=$('#nt-card'),st=$('#t-settings');
  if(nt&&st){st.appendChild(nt);nt.classList.remove('hide')}
  lgLoad();abLoadSources();ntLoad();lgPollJob();
  setInterval(()=>{if(!document.hidden)lgLoad()},30000);
}
/* ==== end feature:lastgood ==== */
/* ==== feature:proxy ==== */
// Requests tab: stable /v1 proxy settings, live queue (engine /slots + /metrics, proxy
// in-flight/queued) and the request inspector. Polls only while the tab is visible.
let RQ_STATUS=null,RQ_CFG=null,RQ_ROWS=[],RQ_TIMER=null;
function proxyCopyBtn(){
  const s=RQ_STATUS;
  if(!s||!s.running)return '';
  return '<button class="btn xs" data-copy="'+esc(s.base_url)+'" title="Stable proxy: routes to whichever engine is live">Copy proxy URL</button>';
}
function agProxyRow(p){
  const up=Boolean(p&&p.running);
  const on=up&&localStorage.getItem('ic.agproxy')==='1';
  return '<label class="switch" style="margin:0 0 8px"><input type="checkbox" id="ag-proxy"'+(on?' checked':'')+(up?'':' disabled')+'>'
    +'<span class="track"></span><span class="hint">Point agents at the stable proxy'
    +(up?' <b class="mono">'+esc(p.base_url)+'</b> (configs never need rewriting)':' (proxy not listening: enable it on the Requests tab)')+'</span></label>';
}
document.addEventListener('change',e=>{if(e.target&&e.target.id==='ag-proxy')localStorage.setItem('ic.agproxy',e.target.checked?'1':'0');});
const rqNum=(v,d)=>v==null?'—':(typeof v==='number'?(d!=null?v.toFixed(d):n0(v)):esc(v));
const rqMs=v=>v==null?'—':(v>=1000?(v/1000).toFixed(2)+' s':Math.round(v)+' ms');
function rqStatusTag(r){
  const st=r.status||0,bad=!(st>=200&&st<400)||r.error;
  return '<span class="tag '+(bad?(st===503?'warn':'err'):'ok')+'"'+(r.error?' title="'+esc(r.error)+'"':'')+'>'+(st||'…')+'</span>';
}
async function rqLoadStatus(){
  try{RQ_STATUS=await api('/api/proxy/status')}catch(e){return}
  const s=RQ_STATUS,chip=$('#rq-chip'),nd=$('#nd-requests');
  const cls=s.running?(s.exposed_without_key?'warn':'ok'):(s.enabled?'err':'mut');
  chip.className='tag '+cls;
  chip.textContent=s.running?('listening :'+s.port+(s.queued?' · '+s.queued+' queued':'')+(s.in_flight?' · '+s.in_flight+' in flight':'')):(s.enabled?'not listening':'disabled');
  if(nd){nd.className='ndot'+(s.running?(s.default_engine?' ok':' warn'):'');nd.title='Proxy '+chip.textContent;}
  $('#rq-baseurl').textContent=s.base_url;$('#rq-anthurl').textContent=s.anthropic_base_url;
  rqAgentCards(s);
  const rt=$('#rq-route');
  rt.textContent=s.default_engine?('default → '+s.default_engine):'no engine ready';
  rt.className='tag '+(s.default_engine?'acc':'warn');
  const err=$('#rq-err');
  const msg=s.error||(s.exposed_without_key?'Listening on '+s.bind+' without a client key: anyone on the network can use your engines. Set a key or bind 127.0.0.1.':'');
  err.textContent=msg;err.classList.toggle('hide',!msg);
  const sel=$('#rq-f-engine'),cur=sel.value;
  const names=(s.backends||[]).map(b=>b.name);
  sel.innerHTML='<option value="">all engines</option>'+names.map(n=>'<option'+(n===cur?' selected':'')+'>'+esc(n)+'</option>').join('');
}
async function rqLoadConfig(){
  try{RQ_CFG=await api('/api/proxy/config')}catch(e){return toast('Proxy config: '+e.message,'err')}
  const c=RQ_CFG;
  $('#rq-enabled').checked=Boolean(c.enabled);$('#rq-port').value=c.port;
  $('#rq-bind').value=c.bind_raw||'';$('#rq-bind').placeholder='empty = this machine only ('+(c.bind_default||'127.0.0.1')+')';
  $('#rq-qto').value=c.queue_timeout_s;$('#rq-key').value=c.require_key||'';$('#rq-capture').checked=Boolean(c.capture_bodies);
}
async function rqSave(extra){
  const btn=$('#rq-save');btn.disabled=true;
  try{
    await post('/api/proxy/config',Object.assign({enabled:$('#rq-enabled').checked,port:Number($('#rq-port').value)||8800,
      bind:$('#rq-bind').value.trim(),queue_timeout_s:Number($('#rq-qto').value)||0,
      require_key:$('#rq-key').value.trim(),capture_bodies:$('#rq-capture').checked},extra||{}));
    await rqLoadConfig();await rqLoadStatus();
    toast(RQ_STATUS&&RQ_STATUS.running?'Proxy listening at '+RQ_STATUS.base_url:(RQ_STATUS&&RQ_STATUS.error)||'Proxy disabled',RQ_STATUS&&RQ_STATUS.error?'err':'ok');
  }catch(e){toast('Proxy: '+e.message,'err')}
  finally{btn.disabled=false}
}
async function rqLoadQueue(){
  let d;try{d=await api('/api/proxy/queue')}catch(e){return}
  const p=d.proxy||{in_flight:[],queued:[]};
  $('#rq-qchip').textContent=p.in_flight.length+' in flight · '+p.queued.length+' queued';
  const cards=(d.engines||[]).map(e=>{
    const slots=e.slots||[],busy=slots.filter(s=>s.is_processing).length,m=e.metrics||{};
    return '<div class="card" style="margin:0"><div class="hd" style="margin-bottom:6px"><h2>'+esc(e.name)+'</h2>'
      +'<span class="tag '+(e.state==='ready'?'ok':'warn')+'">'+esc(e.state)+(e.kind==='remote'?' · remote':'')+'</span></div>'
      +(e.slots?'<div class="hint">slots '+busy+' / '+slots.length+' busy</div><div class="rq-slots">'
        +slots.map(s=>'<span class="rq-slot'+(s.is_processing?' busy':'')+'" title="slot '+esc(s.id)+(s.n_ctx?' · ctx '+n0(s.n_ctx):'')+(s.n_decoded!=null?' · decoded '+n0(s.n_decoded):'')+'">'+esc(s.id)+'</span>').join('')+'</div>'
        :'<div class="hint">slots: '+esc(e.slots_error||'n/a')+'</div>')
      +(e.metrics?'<div class="kvs"><span class="tag">processing <b>'+rqNum(m.requests_processing)+'</b></span><span class="tag">deferred <b>'+rqNum(m.requests_deferred)+'</b></span>'
        +(m.draft_acceptance!=null?'<span class="tag acc">draft acc <b>'+(m.draft_acceptance*100).toFixed(1)+'%</b></span>':'')+'</div>'
        :'<div class="hint">metrics: '+esc(e.metrics_error||'n/a')+'</div>')
      +'</div>';
  });
  const pl=p.in_flight.concat(p.queued);
  cards.push('<div class="card" style="margin:0"><div class="hd" style="margin-bottom:6px"><h2>Proxy</h2><span class="tag mut">'+pl.length+' open</span></div>'
    +(pl.length?pl.map(x=>'<div class="hint mono">'+esc(x.phase)+' · '+esc(x.route)+' · '+esc(x.model||'—')+' → '+esc(x.engine||'?')+' · '+x.age_s+'s</div>').join(''):'<div class="hint">idle</div>')+'</div>');
  $('#rq-queue').innerHTML=cards.join('');
}
async function rqLoadRequests(){
  const q=new URLSearchParams({limit:$('#rq-f-limit').value});
  if($('#rq-f-engine').value)q.set('engine',$('#rq-f-engine').value);
  if($('#rq-f-status').value)q.set('status',$('#rq-f-status').value);
  if($('#rq-f-q').value.trim())q.set('q',$('#rq-f-q').value.trim());
  let d;try{d=await api('/api/proxy/requests?'+q)}catch(e){return}
  RQ_ROWS=d.requests||[];
  $('#rq-count').textContent=RQ_ROWS.length+' shown · '+d.total+' logged';
  $('#rq-rows').innerHTML=RQ_ROWS.length?RQ_ROWS.map(r=>'<tr data-rq="'+esc(r.id)+'">'
    +'<td>'+esc(new Date(r.ts*1000).toLocaleTimeString())+'</td><td>'+esc(r.route)+(r.stream?' <span class="tag mut">sse</span>':'')+'</td>'
    +'<td>'+esc(r.model||'—')+'</td><td>'+esc(r.engine||'—')+'</td><td>'+rqStatusTag(r)+'</td>'
    +'<td>'+rqNum(r.prompt_tokens)+'</td><td>'+rqNum(r.cached_tokens)+'</td><td>'+rqNum(r.completion_tokens)+'</td>'
    +'<td>'+rqMs(r.ttft_ms)+'</td><td>'+rqNum(r.prefill_tps,1)+'</td><td>'+rqNum(r.decode_tps,1)+'</td>'
    +'<td>'+(r.draft_acceptance!=null?(r.draft_acceptance*100).toFixed(0)+'%':'—')+'</td><td>'+rqMs(r.duration_ms)+'</td></tr>').join('')
    :'<tr><td colspan="13" class="hint">No requests match. Point a client at '+esc(RQ_STATUS?RQ_STATUS.base_url:'the proxy')+'.</td></tr>';
}
async function rqOpen(id){
  let r;try{r=await api('/api/proxy/requests/'+encodeURIComponent(id))}catch(e){return toast(e.message,'err')}
  $('#rq-dlg-title').textContent=(r.method||'')+' '+r.route+' · '+(r.engine||'no engine');
  const kv=[['id',r.id],['time',new Date(r.ts*1000).toLocaleString()],['client',r.client],['model',r.model],['engine',r.engine],
    ['status',r.status],['stream',r.stream?'yes':'no'],['prompt',r.prompt_tokens],['cached',r.cached_tokens],['completion',r.completion_tokens],
    ['ttft',rqMs(r.ttft_ms)],['prefill t/s',r.prefill_tps],['decode t/s',r.decode_tps],['draft',r.draft_n!=null?(r.draft_accepted||0)+' / '+r.draft_n:null],
    ['queued',r.queued_ms!=null?rqMs(r.queued_ms)+(r.queued_for?' for '+r.queued_for:''):null],['duration',rqMs(r.duration_ms)],
    ['bytes',(r.req_bytes||0)+' in / '+(r.resp_bytes||0)+' out']].filter(x=>x[1]!=null&&x[1]!=='');
  const body=$('#rq-dlg-body');
  body.innerHTML='<div class="kvs" style="margin-bottom:10px">'+kv.map(x=>'<span class="tag">'+esc(x[0])+' <b>'+esc(x[1])+'</b></span>').join('')+'</div>'
    +(r.error?'<p class="hint" style="color:var(--warn,#c80)">'+esc(r.error)+'</p>':'')
    +'<h3 style="margin:8px 0 4px">Rendered prompt</h3><pre class="log" id="rq-tpl">'+(r.req_body?'rendering via /apply-template…':'Turn on body capture to see the request and its rendered prompt.')+'</pre>'
    +(r.req_body?'<h3 style="margin:8px 0 4px">Request body</h3><pre class="log">'+esc(r.req_body)+'</pre>':'')
    +(r.resp_body?'<h3 style="margin:8px 0 4px">Response body</h3><pre class="log">'+esc(r.resp_body)+'</pre>':'');
  const dlg=$('#rq-dlg');if(!dlg.open)dlg.showModal();
  if(r.req_body){
    try{const t=await api('/api/proxy/requests/'+encodeURIComponent(id)+'/template');
      const el=$('#rq-tpl');if(el)el.textContent=t.supported?t.prompt:('Not rendered: '+t.detail);}
    catch(e){const el=$('#rq-tpl');if(el)el.textContent='Not rendered: '+e.message;}
  }
}
let RQ_TICKS=0;
function rqTick(){
  if(document.hidden)return;
  RQ_TICKS++;
  if(tab!=='requests'){if(RQ_TICKS%4===0)poll('rqstatus',rqLoadStatus);return;}
  if(!RQ_CFG)poll('rqcfg',rqLoadConfig);
  poll('rqstatus',rqLoadStatus);poll('rqqueue',rqLoadQueue);
  if($('#rq-live').checked)poll('rqreqs',rqLoadRequests);
}
function rqInit(){
  $('#rq-copyurl').addEventListener('click',()=>RQ_STATUS&&copy(RQ_STATUS.base_url,'Proxy base URL'));
  $('#rq-copyanth').addEventListener('click',()=>RQ_STATUS&&copy(RQ_STATUS.anthropic_base_url,'Anthropic base URL'));
  $('#rq-copykey').addEventListener('click',()=>{const k=$('#rq-key').value.trim();if(!k)return toast('No client key set','warn');copy(k,'Proxy key')});
  $('#rq-genkey').addEventListener('click',async()=>{
    if(RQ_CFG&&RQ_CFG.require_key&&!(await confirmDlg('Replace proxy key?','Clients using the current key will get 401 until they are updated.','Replace',true)))return;
    rqSave({regenerate_key:true});
  });
  $('#rq-save').addEventListener('click',()=>rqSave());
  $('#rq-clear').addEventListener('click',async()=>{
    if(!(await confirmDlg('Clear request log?','Removes every logged proxy request.','Clear',true)))return;
    try{await api('/api/proxy/requests',{method:'DELETE'});rqLoadRequests();toast('Request log cleared','ok')}catch(e){toast(e.message,'err')}
  });
  ['#rq-f-engine','#rq-f-status','#rq-f-limit'].forEach(s=>$(s).addEventListener('change',rqLoadRequests));
  let qt=null;$('#rq-f-q').addEventListener('input',()=>{clearTimeout(qt);qt=setTimeout(rqLoadRequests,250)});
  $('#rq-rows').addEventListener('click',e=>{const tr=e.target.closest('tr[data-rq]');if(tr)rqOpen(tr.dataset.rq)});
  const nb=$('.nav button[data-t="requests"]');
  if(nb)nb.addEventListener('click',()=>{rqLoadConfig();rqLoadStatus().then(()=>{rqLoadQueue();rqLoadRequests();});});
  rqLoadStatus().then(()=>{if(tab==='requests'){rqLoadConfig();rqLoadQueue();rqLoadRequests();}});
  if(!RQ_TIMER)RQ_TIMER=setInterval(rqTick,2500);
}
/* ==== end feature:proxy ==== */

/* ==== feature:remote ==== */
TAB_TITLES.remote='Remote Engines';
let RM={hosts:[]},RM_AT=0,RM_EDIT=null,RM_LOGID=null;
const RM_TONE={up:'ok',loading:'warn',degraded:'warn',down:'err',unknown:'mut',disabled:'mut'};
const rmV=(v,suf)=>(v==null||v==='')?'—':esc(String(v))+(suf||'');
const rmHost=id=>(RM.hosts||[]).find(h=>h.id===id);
async function loadRemote(){
  RM_AT=Date.now();   // also on failure, so the 1 s ticker does not hammer a failing endpoint
  try{RM=await api('/api/remote')}
  catch(e){$('#rm-list').innerHTML='<p class="hint">Could not load remote hosts: '+esc(e.message)+'</p>';return}
  renderRemote();rmChatSync();
}
function rmCard(h){
  const s=h.status||{},st=s.state||'unknown';
  const hist=(s.history||[]).slice(-40),live=s.live_tok_s;
  const kv=[['model',s.model],['ctx',s.ctx],['build',s.build],['slots',s.total_slots!=null?(s.slots_busy||0)+'/'+s.total_slots+' busy':null],
    ['queue',s.requests_processing!=null?s.requests_processing+' running · '+s.requests_deferred+' deferred':null],['latency',s.latency_ms!=null?s.latency_ms+' ms':null]];
  const ssh=h.ssh&&h.ssh.unit;
  return '<div class="card sub" style="margin:0" data-rmid="'+esc(h.id)+'">'
    +'<div class="hd" style="margin-bottom:6px"><h2>'+esc(h.name)+'</h2><span class="tag '+(RM_TONE[st]||'mut')+'">'+esc(st)+(s.fails&&st!=='down'?' · '+s.fails+' fail':'')+'</span></div>'
    +'<div class="hint mono" style="margin-bottom:6px;word-break:break-all">'+esc(h.base_url)+(h.has_api_key?' · key '+esc(h.api_key):'')+'</div>'
    +'<div class="stat"><span>'+(live!=null?esc(live):'—')+'</span> <small>tok/s live</small>'
    +(s.avg_tok_s!=null?' <small class="hint">· avg '+esc(s.avg_tok_s)+'</small>':'')+'</div>'
    +(s.metrics_enabled===false?'<p class="hint" style="margin:2px 0">/metrics is off on this server (start it with --metrics for tok/s).</p>':'')
    +(hist.length?'<div style="color:var(--primary)">'+spark(hist)+'</div>':'')
    +(kv.some(x=>x[1]!=null&&x[1]!=='')?'<div class="kvs" style="margin:8px 0">'+kv.filter(x=>x[1]!=null&&x[1]!=='').map(x=>'<span class="tag">'+esc(x[0])+' <b>'+rmV(x[1])+'</b></span>').join('')+'</div>':'')
    +(s.auth_error?'<p class="hint" style="color:var(--err)">The server refused the API key (401).</p>':'')
    +(s.error&&st!=='up'?'<p class="hint" style="color:var(--err);word-break:break-word">Last check failed: '+esc(s.error)+'</p>':'')
    +(s.is_sleeping?'<p class="hint">Model is sleeping (unloads on idle; the next request reloads it).</p>':'')
    +'<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px">'
    +'<button type="button" class="btn xs primary" data-rm-act="bench"'+(st==='up'?'':' disabled')+'>Bench</button>'
    +'<button type="button" class="btn xs" data-rm-act="chat"'+(h.enabled&&st!=='down'?'':' disabled')+'>Chat</button>'
    +'<button type="button" class="btn xs" data-rm-act="refresh">Refresh</button>'
    +(ssh?'<button type="button" class="btn xs acc2" data-rm-act="ssh" data-a="start">Start</button>'
      +'<button type="button" class="btn xs acc2" data-rm-act="ssh" data-a="restart">Restart</button>'
      +'<button type="button" class="btn xs danger" data-rm-act="ssh" data-a="stop">Stop</button>'
      +'<button type="button" class="btn xs" data-rm-act="logs">Logs</button>':'')
    +'<button type="button" class="btn xs" data-rm-act="edit">Edit</button>'
    +'<button type="button" class="btn xs danger" data-rm-act="del">Delete</button>'
    +'</div></div>';
}
function renderRemote(){
  const hs=RM.hosts||[];
  $('#rm-list').innerHTML=hs.length?hs.map(rmCard).join(''):'<p class="hint">No remote hosts yet. Add one with <b>+ Add host</b>.</p>';
  const up=hs.filter(h=>(h.status||{}).state==='up').length,bad=hs.filter(h=>['down','degraded'].includes((h.status||{}).state)).length;
  $('#rm-sum').textContent=hs.length?up+'/'+hs.length+' up':'';
  const d=$('#nd-remote');if(d)d.className='ndot'+(bad?' warn':up?' ok':'');
}
function rmChatSync(){
  const sel=$('#chatremote'),hs=(RM.hosts||[]).filter(h=>h.enabled);
  const want=localStorage.getItem('ic.remotechat')||'';
  const h=want&&rmHost(want);
  if(want&&(!h||!h.enabled))localStorage.removeItem('ic.remotechat');
  window.RC_TARGET=(h&&h.enabled)?{alias:(h.status&&h.status.model)||h.name,port:h.name,src:'remote',target:'remote:'+h.id}:null;
  sel.innerHTML='<option value="">Local engine</option>'+hs.map(x=>'<option value="'+esc(x.id)+'">Remote · '+esc(x.name)+'</option>').join('');
  sel.value=window.RC_TARGET?h.id:'';
  sel.classList.toggle('hide',!hs.length);
  drawChatTarget();
}
$('#chatremote').addEventListener('change',e=>{
  if(e.target.value)localStorage.setItem('ic.remotechat',e.target.value);else localStorage.removeItem('ic.remotechat');
  rmChatSync();
});
async function loadRemoteRpc(){
  try{
    const d=await api('/api/remote/rpc/info');
    const on=!!(d.supported&&d.endpoints);
    $('#ld-rpc-field').classList.toggle('hide',!on);
    if(!on)$('#ld-rpc').checked=false;
    $('#ld-rpc-eps').textContent=d.endpoints||'';
  }catch(e){}
}
function rmOpenDlg(h){
  RM_EDIT=h||null;
  $('#rm-dlgtitle').textContent=h?'Edit '+h.name:'Add remote host';
  $('#rm-name').value=h?h.name:'';$('#rm-url').value=h?h.base_url:'';
  $('#rm-key').value=h&&h.has_api_key?h.api_key:'';
  $('#rm-key').placeholder=h&&h.has_api_key?'leave as-is to keep, clear to remove':'--api-key of the remote server';
  $('#rm-prio').value=h?(h.priority||0):0;$('#rm-enabled').checked=h?!!h.enabled:true;
  const ss=(h&&h.ssh)||{};$('#rm-sshhost').value=ss.host||'';$('#rm-sshuser').value=ss.user||'';$('#rm-sshunit').value=ss.unit||'';
  $('#rm-rpc').value=(h&&h.rpc_endpoint)||'';
  $('#rm-testres').textContent='';
  $('#rmdlg').showModal();$('#rm-name').focus();
}
function rmForm(){
  const b={name:$('#rm-name').value.trim(),base_url:$('#rm-url').value.trim(),api_key:$('#rm-key').value,
    priority:Number($('#rm-prio').value)||0,enabled:$('#rm-enabled').checked,rpc_endpoint:$('#rm-rpc').value.trim()};
  const sh=$('#rm-sshhost').value.trim(),su=$('#rm-sshuser').value.trim(),sn=$('#rm-sshunit').value.trim();
  if(sh||su||sn)b.ssh={host:sh,user:su,unit:sn||null};else if(RM_EDIT)b.clear_ssh=true;
  return b;
}
$('#rm-add').addEventListener('click',()=>rmOpenDlg(null));
$('#rm-test').addEventListener('click',async()=>{
  const b=rmForm(),box=$('#rm-testres'),btn=$('#rm-test');
  if(!b.base_url){box.textContent='Enter a base URL first.';return}
  btn.disabled=true;box.textContent='Testing…';
  try{
    const r=await post('/api/remote/test',{base_url:b.base_url,api_key:b.api_key,id:RM_EDIT?RM_EDIT.id:null});
    if(!r.reachable)box.innerHTML='<span style="color:var(--err)">Unreachable: '+esc(r.error||'no answer')+'</span>';
    else box.innerHTML='<span style="color:var(--'+(r.ok?'success':'err')+')">'+(r.health==='loading'?'Reachable, model still loading':'Reachable')
      +(r.auth_error?' · API key refused (401)':'')+'</span> · '+esc(r.latency_ms)+' ms'
      +(r.model?' · <b>'+esc(r.model)+'</b>':'')+(r.ctx?' · ctx '+esc(r.ctx):'')+(r.build?' · '+esc(r.build):'')
      +(r.metrics_enabled===false?' · /metrics off':'')+(r.slots_enabled===false?' · /slots off':'');
  }catch(e){box.innerHTML='<span style="color:var(--err)">'+esc(e.message)+'</span>'}
  btn.disabled=false;
});
$('#rm-form').addEventListener('submit',async e=>{
  e.preventDefault();
  const b=rmForm(),btn=$('#rm-save');btn.disabled=true;
  try{
    if(RM_EDIT)await api('/api/remote/'+encodeURIComponent(RM_EDIT.id),{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});
    else await post('/api/remote',b);
    $('#rmdlg').close();toast('Saved '+(b.name||b.base_url),'ok');
    loadRemote();loadRemoteRpc();
igLoadHosts();
  }catch(err){toast('Save failed: '+err.message,'err')}
  btn.disabled=false;
});
async function rmLogs(id){
  RM_LOGID=id;const h=rmHost(id);
  $('#rm-logcard').classList.remove('hide');$('#rm-logtitle').textContent='Remote log · '+(h?h.name:id);
  $('#rm-log').textContent='Fetching journalctl over ssh…';
  try{const r=await api('/api/remote/'+encodeURIComponent(id)+'/logs');$('#rm-log').textContent=r.stdout||'(empty)';$('#rm-log').scrollTop=1e9}
  catch(e){$('#rm-log').textContent='ssh failed: '+e.message}
}
$('#rm-logref').addEventListener('click',()=>{if(RM_LOGID)rmLogs(RM_LOGID)});
$('#rm-logclose').addEventListener('click',()=>{RM_LOGID=null;$('#rm-logcard').classList.add('hide')});
$('#rm-list').addEventListener('click',async e=>{
  const b=e.target.closest('[data-rm-act]');if(!b)return;
  const id=b.closest('[data-rmid]').dataset.rmid,h=rmHost(id);if(!h)return;
  const act=b.dataset.rmAct,u='/api/remote/'+encodeURIComponent(id);
  if(act==='edit')return rmOpenDlg(h);
  if(act==='logs')return rmLogs(id);
  if(act==='chat'){localStorage.setItem('ic.remotechat',id);rmChatSync();setTab('chat');return}
  if(act==='del'){
    if(!await confirmDlg('Delete remote host','Remove <b>'+esc(h.name)+'</b> ('+esc(h.base_url)+') from the console? The remote server is not touched.','Delete',true))return;
    try{await api(u,{method:'DELETE'});toast('Deleted '+h.name,'ok');loadRemote();loadRemoteRpc()}catch(err){toast('Delete failed: '+err.message,'err')}
    return;
  }
  const old=b.textContent;b.disabled=true;
  try{
    if(act==='refresh'){await post(u+'/refresh',{});await loadRemote()}
    else if(act==='bench'){
      b.textContent='Benching…';
      const r=await post(u+'/bench',{runs:1,warmup:true});
      toast(h.name+': '+r.tok_s+' tok/s gen · '+r.prompt_s+' tok/s prefill · TTFT '+r.ttft_ms+' ms','ok',8000);
      if(typeof loadBenchmarks==='function')loadBenchmarks();
    }else if(act==='ssh'){
      const a=b.dataset.a;
      if(a!=='start'&&!await confirmDlg(a==='stop'?'Stop remote engine':'Restart remote engine',
        esc(a)+' <code>'+esc(h.ssh.unit)+'</code> on <b>'+esc(h.ssh.user+'@'+h.ssh.host)+'</b>? Requests in flight there are interrupted.',a==='stop'?'Stop':'Restart',true)){b.disabled=false;return}
      b.textContent='…';
      await post(u+'/ssh',{action:a});
      toast(h.name+': systemctl --user '+a+' '+h.ssh.unit+' ok','ok');
      setTimeout(loadRemote,1500);
    }
  }catch(err){toast(h.name+': '+err.message,'err',12000)}
  b.disabled=false;b.textContent=old;
});
setInterval(()=>{
  if(document.hidden)return;
  const every=tab==='remote'?5000:30000;
  if(Date.now()-RM_AT>=every)poll('remote',loadRemote);
},1000);
/* ==== end feature:remote ==== */

/* ==== feature:images ==== */
TAB_TITLES.images='Image Generation';
const IG={hosts:[],host:null,wfs:null,form:null,jobs:[],at:0,edit:null,tplAll:false,tplTimer:null};
const igU=p=>'/api/images/'+encodeURIComponent(IG.host)+p;
const igHost=()=>(IG.hosts||[]).find(h=>h.id===IG.host)||null;
const igIsA1=h=>!!h&&h.kind==='a1111';
const igGiB=b=>b==null?'—':(b/1073741824).toFixed(1)+' GiB';
const igDev=n=>String(n||'GPU').replace(/^cuda:\d+\s*/,'').replace(/\s*:\s*native$/,'');
const igViewUrl=o=>igU('/view?filename='+encodeURIComponent(o.filename)+'&subfolder='+encodeURIComponent(o.subfolder||'')+'&type='+encodeURIComponent(o.type||'output'));
const igViewFor=(host,o,dl)=>'/api/images/'+encodeURIComponent(host)+'/view?filename='+encodeURIComponent(o.filename)+'&subfolder='+encodeURIComponent(o.subfolder||'')+'&type='+encodeURIComponent(o.type||'output')+(dl?'&download=1':'');
const IG_VIDEO_RE=/\.(mp4|webm|mov|mkv|m4v)$/i;
const igIsVideo=o=>(o&&o.media==='video')||IG_VIDEO_RE.test((o&&o.filename)||'');
function igShotHtml(host,o,pid,pick){
  const u=igViewFor(host,o),vid=igIsVideo(o),d=' data-host="'+esc(host)+'" data-fn="'+esc(o.filename)+'" data-sub="'+esc(o.subfolder||'')+'" data-type="'+esc(o.type||'output')+'" data-pid="'+esc(pid||'')+'" data-media="'+(vid?'video':'image')+'"';
  // videos: first frame as poster, play muted on hover, full player in a new tab
  const img=vid?'<video src="'+esc(u)+'#t=0.1" muted loop playsinline preload="metadata" aria-label="'+esc(o.filename)+'"></video><span class="ig-vbadge" aria-hidden="true">▶</span>'
    :'<img src="'+esc(u)+'" alt="'+esc(o.filename)+'" loading="lazy" data-igcheck="1">';
  if(pick)return '<div class="ig-shot" role="button" tabindex="0" data-igpick="1"'+d+' title="'+esc(o.filename)+'">'+img+'</div>';
  return '<div class="ig-shot"'+d+' title="'+esc(o.filename)+'"><a href="'+esc(u)+'" target="_blank" rel="noopener">'+img+'</a>'
    +'<div class="ig-tools"><button type="button" data-igact="save" title="Save as…" aria-label="Save image as">⬇</button>'
    +'<button type="button" data-igact="ref" title="Use as reference image" aria-label="Use as reference image">↪</button>'
    +(pid?'<button type="button" data-igact="recall" title="Reuse this image\'s prompt" aria-label="Reuse this image\'s prompt">📝</button>'
      +'<button type="button" data-igact="pbsave" title="Save this image\'s prompt to the prompt bank, with the image as thumbnail" aria-label="Save prompt to bank">★</button>':'')
    +'<button type="button" data-igact="del" title="Delete image" aria-label="Delete image">🗑</button></div></div>';
}
const igValsKey=()=>'ic.img.vals.'+IG.host+'.'+($('#ig-wf').value||'');
async function igLoadHosts(){
  IG.at=Date.now();
  try{const r=await api('/api/images');IG.hosts=r.hosts||[];IG.progress=!!r.progress_available}
  catch(e){$('#ig-state').textContent='error: '+e.message;$('#ig-state').className='tag err';return}
  const want=IG.host||localStorage.getItem('ic.img.host');
  IG.host=(IG.hosts.find(h=>h.id===want)||IG.hosts[0]||{}).id||null;
  igRenderHost();
}
function igRenderHost(){
  const hs=IG.hosts||[],h=igHost(),sel=$('#ig-host');
  sel.innerHTML=hs.map(x=>'<option value="'+esc(x.id)+'">'+esc(x.name)+'</option>').join('');
  sel.value=IG.host||'';sel.classList.toggle('hide',hs.length<2);
  ['#ig-open','#ig-free','#ig-edit'].forEach(s=>$(s).classList.toggle('hide',!h));
  $('#ig-empty').classList.toggle('hide',!!h);$('#ig-work').classList.toggle('hide',!h);$('#ig-info').classList.toggle('hide',!h);
  const d=$('#nd-images');
  if(!h){$('#ig-state').textContent='';if(d)d.className='ndot';return}
  const a1=igIsA1(h);
  $('#ig-open').href=h.base_url+'/';
  $('#ig-open').textContent=a1?'Open web UI ↗':'Open in ComfyUI ↗';
  $('#ig-free').title=a1?'Unload the checkpoint (POST /sdapi/v1/unload-checkpoint)':"Unload ComfyUI's models and free its VRAM (POST /free)";
  $('#ig-importlbl').classList.toggle('hide',a1);$('#ig-tplrow').classList.toggle('hide',a1);
  const s=h.status||{},up=!!s.reachable;
  $('#ig-state').className='tag '+(s.disabled?'mut':up?'ok':'err');
  $('#ig-state').textContent=s.disabled?'disabled':up?'up · '+(s.latency_ms!=null?s.latency_ms+' ms':''):'down';
  $('#ig-state').title=s.error||'';
  if(d)d.className='ndot'+(up?' ok':s.disabled?'':' warn');
  const kv=[];
  if(up){
    if(a1){kv.push([h.kind_label,'API']);if(s.checkpoint)kv.push(['checkpoint',s.checkpoint])}
    else kv.push(['ComfyUI',s.version]);
    (s.devices||[]).forEach(x=>kv.push([igDev(x.name),igGiB(x.vram_free)+' free of '+igGiB(x.vram_total)]));
    kv.push(['queue',(s.queue_running||0)+' running · '+(s.queue_pending||0)+' pending']);
    if(!a1&&h.previews&&!IG.progress)kv.push(['live progress','install the websockets package']);
  }else if(s.error)kv.push(['error',s.error]);
  $('#ig-info').innerHTML=kv.map(x=>'<span class="tag">'+esc(x[0])+' <b>'+esc(x[1]==null?'—':x[1])+'</b></span>').join('');
  igLoadGpus();
}
// Which GPU a local ComfyUI unit runs on (Images header select). Hidden for remote/A1111 hosts.
async function igLoadGpus(){
  const sel=$('#ig-gpu'),h=igHost();
  if(!h||igIsA1(h)||IG.gpuBusy){if(!IG.gpuBusy)sel.classList.add('hide');return}
  let r;try{r=await api(igU('/gpus'))}catch(_){sel.classList.add('hide');return}
  if(!r.gpus||r.gpus.length<2){sel.classList.add('hide');return}
  IG.gpus=r;
  sel.innerHTML=r.gpus.map(g=>'<option value="'+g.index+'">GPU: '+esc(g.name)+(g.memory_total?' · '+Math.round(g.memory_total/1073741824)+' GB':'')+'</option>').join('');
  sel.value=String(r.current);sel.classList.remove('hide');
}
$('#ig-gpu').addEventListener('change',async e=>{
  const sel=e.target,r=IG.gpus,idx=+sel.value,g=r&&r.gpus.find(x=>x.index===idx);
  if(!r||!g||idx===r.current)return;
  const from=(r.gpus.find(x=>x.index===r.current)||{}).name||'its current GPU';
  const note=g.integrated?'<br>Integrated graphics share system RAM: renders take several times longer, but the discrete card stays free for a chat model.':'';
  if(!await confirmDlg('Move ComfyUI','Restart <code>'+esc(r.unit)+'</code> on <b>'+esc(g.name)+'</b> instead of '+esc(from)+'? Loaded models are dropped; the next render reloads them.'+note,'Move')){sel.value=String(r.current);return}
  const go=async force=>{
    IG.gpuBusy=true;sel.disabled=true;toast('Moving ComfyUI to '+g.name+'…','info',8000);
    try{const x=await post(igU('/gpu'),{index:idx,force});toast('ComfyUI is running on '+x.gpu,'ok')}
    catch(err){
      IG.gpuBusy=false;sel.disabled=false;
      if(!force&&/409|free|job/.test(err.message)&&await confirmDlg('Move anyway?',esc(err.message),'Move anyway',true))return go(true);
      toast('Move failed: '+err.message,'err',10000);sel.value=String(r.current);return;
    }
    IG.gpuBusy=false;sel.disabled=false;igLoadHosts();
  };
  go(false);
});
async function igOnTab(){
  await poll('imghosts',igLoadHosts);
  if(IG.host&&!IG.wfs)igLoadWorkflows();
}
function igWfOptions(){
  const w=IG.wfs||{},g=(lbl,arr)=>arr.length?'<optgroup label="'+esc(lbl)+'">'+arr.map(x=>'<option value="'+esc(x.id)+'"'+(x.title?' title="'+esc(x.title)+'"':'')+'>'+esc(x.name)+'</option>').join('')+'</optgroup>':'';
  const tpl=(w.templates||[]).map(t=>t.media==='video'&&!/^🎬/.test(t.name)?Object.assign({},t,{name:'🎬 '+t.name}):t),ready=tpl.filter(t=>t.status==='ready'),subs=tpl.filter(t=>t.status==='subs'),need=tpl.filter(t=>t.status==='download');
  const subsOpts=subs.map(t=>Object.assign({},t,{title:'Uses installed variants: '+Object.entries(t.substitutes||{}).map(x=>x[0]+' → '+x[1]).join(', ')}));
  const needOpts=need.map(t=>Object.assign({},t,{name:t.name+' (needs '+(t.missing_models.length?t.missing_models.length+' model'+(t.missing_models.length>1?'s':''):'nodes')+')',
    title:(t.missing_models.length?'Missing: '+t.missing_models.join(', '):'')+(t.missing_nodes.length?' Missing nodes: '+t.missing_nodes.join(', '):'')}));
  return {html:g('Built in',w.builtin||[])+g('Saved in ComfyUI',w.user||[])+g('Imported into the panel',w.panel||[])
    +g('ComfyUI templates (ready to run)',ready)+g('ComfyUI templates (with installed model variants)',subsOpts)+(IG.tplAll?g('ComfyUI templates (need downloads)',needOpts):''),
    all:(w.builtin||[]).concat(w.user||[],w.panel||[],ready,subs,IG.tplAll?need:[]),ready:ready.length+subs.length,need:need.length};
}
async function igLoadWorkflows(keep,refresh){
  if(!IG.host)return;
  const sel=$('#ig-wf'),prev=keep||sel.value||localStorage.getItem('ic.img.wf.'+IG.host)||'';
  if(!IG.wfs)sel.innerHTML='<option value="">Loading…</option>';
  try{IG.wfs=await api(igU('/workflows'+(refresh?'?refresh=1':'')))}
  catch(e){sel.innerHTML='<option value="">(unavailable)</option>';$('#ig-form').innerHTML='<p class="hint" style="color:var(--err)">'+esc(e.message)+'</p>';return}
  const o=igWfOptions(),w=IG.wfs;
  sel.innerHTML=o.all.length?'<option value="">Choose a workflow…</option>'+o.html:'<option value="">No workflows yet</option>';
  const a1=igIsA1(igHost());
  let hint=a1?'A1111-style servers have no workflows: the built-in text-to-image form maps to <code>/sdapi/v1/txt2img</code>.'
    :o.all.length?'Workflows saved in ComfyUI appear automatically. Edit them there with <b>Open in ComfyUI</b>.'
    :'Save a workflow in ComfyUI (Workflow &gt; Save) or import one here.';
  if(w.user_error)hint='<span style="color:var(--err)">Could not list ComfyUI workflows: '+esc(w.user_error)+'</span>';
  $('#ig-wfhint').innerHTML=hint;
  const ts=$('#ig-tplstate');
  ts.textContent=w.templates_state==='scanning'?'Checking official templates against installed models…'
    :w.templates_state==='error'?'Templates unavailable: '+(w.templates_error||'error')
    :w.templates_state==='done'?o.ready+' ready · '+o.need+' need downloads':'';
  clearTimeout(IG.tplTimer);
  if(w.templates_state==='scanning')IG.tplTimer=setTimeout(()=>{if(tab==='images')igLoadWorkflows()},2500);
  if(o.all.some(x=>x.id===prev))sel.value=prev;
  // re-polls while templates scan must not rebuild the form (it would drop unsaved edits)
  if(!IG.form||IG.form.workflow!==sel.value)igLoadForm();
}
function igFieldHtml(f){
  const id='igf-'+f.key.replace(/[^A-Za-z0-9_-]/g,'_'),v=f.value;
  const lab='<label for="'+id+'" title="'+esc(f.class_type+' #'+f.node+' · '+f.input+(f.subgraph?' · in '+f.subgraph:''))+'">'+esc(f.label)+'</label>';
  const attrs=' id="'+id+'" data-igkey="'+esc(f.key)+'" data-igtype="'+f.type+'"';
  let inp;
  if(f.type==='text')inp='<textarea'+attrs+' rows="'+(f.role==='negative'?2:f.group==='prompt'?4:2)+'" style="resize:vertical">'+esc(v==null?'':v)+'</textarea>'
    +(f.group==='prompt'?pbFieldTools(id):'');
  else if(f.type==='combo'){
    const ch=(f.choices||[]).map(String);let cur=String(v);
    let note='';
    if(ch.length&&!ch.includes(cur)&&f.suggested&&ch.includes(String(f.suggested))){
      note='<span class="hint">Workflow names '+esc(cur)+'; using the installed '+esc(f.suggested)+'</span>';cur=String(f.suggested);
    }
    const missing=ch.length&&!ch.includes(cur);
    if(!ch.includes(cur))ch.unshift(cur);
    inp='<select'+attrs+'>'+ch.map(c=>'<option'+(c===cur?' selected':'')+'>'+esc(c)+'</option>').join('')+'</select>'
      +(missing?'<span class="hint" style="color:var(--err)">Not installed on this server: pick another</span>':note);
  }
  else if(f.type==='bool')return '<div class="field"><label class="switch"><input type="checkbox"'+attrs+(v?' checked':'')+'><span class="track"></span><span class="hint">'+esc(f.label)+'</span></label></div>';
  else if(f.type==='int'||f.type==='float'){
    const st=f.step!=null?f.step:(f.type==='int'?1:'any');
    inp='<input type="number"'+attrs+' value="'+esc(v)+'"'+(f.min!=null?' min="'+esc(f.min)+'"':'')+(f.max!=null?' max="'+esc(f.max)+'"':'')+' step="'+esc(f.type==='int'?Math.max(1,Math.round(Number(st))||1):st)+'">';
    if(f.role==='seed')inp='<div style="display:flex;gap:6px">'+inp+'<button type="button" class="btn xs" data-igdice="'+id+'" title="Random seed">🎲</button></div>';
  }
  else if(f.type==='image')inp='<div class="ig-imgfield" data-igimg="'+id+'"><div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap"><input type="text"'+attrs+' value="'+esc(v==null?'':v)+'" style="flex:1;min-width:10rem" placeholder="Paste an image or an image URL here" title="Paste an image (Cmd/Ctrl+V), paste or type an image URL and press Enter, or drop a file">'
    +'<label class="btn xs" for="'+id+'-file">Upload…</label><input type="file" id="'+id+'-file" data-igup="'+id+'" accept="image/*" class="hide">'
    +'<button type="button" class="btn xs" data-igrecent="'+id+'" title="Use one of this server\'s recent outputs">Recent…</button></div>'
    +'<span class="hint">Upload, paste or drop an image, paste a URL, or pick a recent render.</span></div>'
    +'<img class="ig-thumb'+(v?'':' hide')+'" data-igprev="'+id+'" alt=""'+(v?' src="'+esc(igViewUrl({filename:String(v).split('/').pop(),subfolder:String(v).split('/').slice(0,-1).join('/'),type:'input'}))+'"':'')+'>';
  else if(f.type==='video')inp='<div class="ig-imgfield" data-igimg="'+id+'" data-igvideo="1"><div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap"><input type="text"'+attrs+' value="'+esc(v==null?'':v)+'" style="flex:1;min-width:10rem" placeholder="Upload or drop a video" title="Upload or drop an MP4, MOV, WebM or MKV file, or pick a recent video">'
    +'<label class="btn xs" for="'+id+'-file">Upload…</label><input type="file" id="'+id+'-file" data-igup="'+id+'" accept="video/*" class="hide">'
    +'<button type="button" class="btn xs" data-igrecent="'+id+'" title="Use one of this server\'s recent videos">Recent…</button></div>'
    +'<span class="hint">Upload or drop a video (512 MB max), or pick a recent one.</span></div>'
    +'<video class="ig-thumb'+(v?'':' hide')+'" data-igprev="'+id+'" muted loop playsinline controls preload="metadata"'+(v?' src="'+esc(igViewUrl({filename:String(v).split('/').pop(),subfolder:String(v).split('/').slice(0,-1).join('/'),type:'input'}))+'"':'')+'></video>';
  else inp='<input type="text"'+attrs+' value="'+esc(v==null?'':v)+'">';
  return '<div class="field"'+(f.type==='text'||f.type==='image'||f.type==='video'?' style="grid-column:1 / -1"':'')+'>'+lab+inp+'</div>';
}
async function igLoadForm(refresh){
  const wf=$('#ig-wf').value,box=$('#ig-form');
  IG.form=null;$('#ig-go').disabled=true;
  $('#ig-wfdel').classList.toggle('hide',!wf.startsWith('panel:'));
  if(!wf){box.innerHTML='';return}
  localStorage.setItem('ic.img.wf.'+IG.host,wf);
  box.innerHTML='<p class="hint">Reading workflow…</p>';
  try{IG.form=await api(igU('/form?workflow='+encodeURIComponent(wf)+(refresh?'&refresh=1':'')))}
  catch(e){box.innerHTML='<p class="hint" style="color:var(--err)">'+esc(e.message)+'</p>';return}
  let saved={};try{saved=JSON.parse(localStorage.getItem(igValsKey())||'{}')}catch(_){}
  const fs=IG.form.fields.map(f=>(f.key in saved&&f.type!=='image')?Object.assign({},f,{value:saved[f.key]}):f);
  const grp=g=>fs.filter(f=>f.group===g);
  const sect=(arr,cls)=>arr.length?'<div class="form-grid'+(cls||'')+'" style="margin-bottom:10px">'+arr.map(igFieldHtml).join('')+'</div>':'';
  const det=(title,arr,open,hint)=>arr.length?'<details'+(open?' open':'')+' style="margin-top:8px"><summary>'+esc(title)+' <span class="hint">('+arr.length+')</span></summary><div style="margin-top:8px">'+(hint?'<p class="hint" style="margin:0 0 8px">'+hint+'</p>':'')+sect(arr)+'</div></details>':'';
  const miss=IG.form.missing_models||[];
  const hard=miss.filter(m=>!m.alternative);
  box.innerHTML=(hard.length?'<div class="ig-warn"><b>Models this workflow expects are not installed:</b> '
      +hard.map(m=>esc(m.name)+' <span class="hint">('+esc(m.directory)+')</span>'+(m.url&&/^https:\/\//.test(m.url)?' <a href="'+esc(m.url)+'" target="_blank" rel="noopener">download</a>':'')).join(', ')
      +'<br><span class="hint">Pick installed models below, or download these into ComfyUI first.</span></div>':'')
    +sect(grp('prompt'))+sect(grp('image'))+sect(grp('main'),' ig-compact')+sect(grp('options'),' ig-compact')
    +det('Models',grp('model'),grp('model').some(f=>f.type==='combo'&&(f.choices||[]).length&&!f.choices.map(String).includes(String(f.value))))+det('Sampler',grp('advanced'))+det('All other inputs',grp('other'))
    +det('Inside subgraphs',grp('internal'),false,'Settings the workflow author kept inside a subgraph. Change them only if you know the workflow.')
    +(IG.form.outputs&&IG.form.outputs.length?'':'<p class="hint" style="color:var(--err)">No output node: add a Save Image node in ComfyUI.</p>')
    +(fs.length?'':'<p class="hint">This workflow has no editable inputs; Generate runs it as saved.</p>');
  $('#ig-go').disabled=false;
}
function igValues(){
  const vals={},save={};
  $$('#ig-form [data-igkey]').forEach(el=>{
    const t=el.dataset.igtype;let v;
    if(t==='bool')v=el.checked;else if(t==='int')v=parseInt(el.value,10);else if(t==='float')v=parseFloat(el.value);else v=el.value;
    if((t==='int'||t==='float')&&!Number.isFinite(v))return;
    vals[el.dataset.igkey]=v;save[el.dataset.igkey]=v;
  });
  try{localStorage.setItem(igValsKey(),JSON.stringify(save))}catch(_){}
  return vals;
}
function igProgressHtml(j){
  const p=(j.st||{}).progress;if(!p)return '';
  let pct=0,txt='';
  if(p.steps>0){pct=Math.round(100*p.step/p.steps);txt=(p.node_class?p.node_class+' · ':'')+'step '+p.step+'/'+p.steps+(p.eta!=null?' · ~'+p.eta+' s left':'')}
  else if(p.nodes_total){pct=Math.round(100*p.nodes_done/p.nodes_total);txt=(p.node_class?p.node_class+' · ':'')+p.nodes_done+'/'+p.nodes_total+' nodes'}
  const pv=p.preview_seq?'<img class="ig-preview" alt="Live preview" src="'+esc('/api/images/'+encodeURIComponent(j.host)+'/jobs/'+encodeURIComponent(j.id)+'/preview?v='+p.preview_seq)+'">':'';
  return '<div class="ig-prog"><div class="bar"><i style="width:'+pct+'%"></i></div><span class="hint">'+esc(txt)+'</span></div>'+pv;
}
function igJobCard(j){
  const st=j.st||{},state=st.state||'queued',el=((j.end||Date.now())-j.t0)/1000;
  const tone={done:'ok',error:'err',running:'acc',queued:'mut',unknown:'warn',lost:'warn',cancelled:'mut'}[state]||'mut';
  const imgs=(st.outputs||[]).filter(o=>o.kind==='images').map(o=>igShotHtml(j.host,o,j.id)).join('');
  return '<div class="ig-job" data-igjob="'+esc(j.id)+'"><div class="kvs" style="margin-bottom:6px"><span class="tag '+tone+'">'+esc(state)+(st.position?' #'+st.position:'')+'</span>'
    +'<span class="tag mut">'+esc((st.secs!=null?st.secs:el.toFixed(0)))+' s</span>'
    +(j.seed!=null?'<span class="tag mut" title="Seed">seed '+esc(j.seed)+'</span>':'')
    +(!j.end&&(state==='queued'||state==='running')?'<button type="button" class="btn xs" data-igcancel="'+esc(j.id)+'" title="Cancel this job" aria-label="Cancel this job">×</button>':'')
    +'<span class="hint" style="flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="'+esc(j.label)+'">'+esc(j.label)+'</span></div>'
    +(state==='running'||state==='queued'?igProgressHtml(j):'')
    +(st.error?'<p class="hint" style="color:var(--err);word-break:break-word">'+esc(st.error)+'</p>':'')
    +(imgs?'<div class="ig-grid">'+imgs+'</div>':'')+'</div>';
}
function igRenderJobs(){
  const box=$('#ig-results');
  if(!IG.jobs.length){box.innerHTML='<p class="hint">Generated images show up here.</p>';return}
  box.innerHTML=IG.jobs.map(igJobCard).join('');
  const busy=IG.jobs.some(j=>!j.end);
  $('#ig-cancel').classList.toggle('hide',!busy);
}
// A finished render that is (almost) one flat colour is usually a NaN / precision failure.
function igCheckBlank(img){
  if(img.dataset.igdone)return;img.dataset.igdone='1';
  try{
    const c=document.createElement('canvas');c.width=c.height=16;const x=c.getContext('2d');x.drawImage(img,0,0,16,16);
    const d=x.getImageData(0,0,16,16).data;let mn=255,mx=0;
    for(let i=0;i<d.length;i+=4){const l=(d[i]+d[i+1]+d[i+2])/3;mn=Math.min(mn,l);mx=Math.max(mx,l)}
    if(mx-mn<3){const a=img.closest('.ig-shot');if(a){a.classList.add('blank');a.title='Blank frame: the model likely produced NaNs (try another precision/dtype or sampler)'}}
  }catch(_){}
}
// video results: play muted while hovered, back to the first frame on leave
$('#ig-results').addEventListener('mouseover',e=>{const v=e.target.closest('.ig-shot')&&e.target.closest('.ig-shot').querySelector('video');if(v&&v.paused)v.play().catch(()=>{})});
$('#ig-results').addEventListener('mouseout',e=>{const s=e.target.closest('.ig-shot');if(!s||s.contains(e.relatedTarget))return;const v=s.querySelector('video');if(v){v.pause();try{v.currentTime=0.1}catch(_){}}});
$('#ig-results').addEventListener('load',e=>{if(e.target.dataset&&e.target.dataset.igcheck)igCheckBlank(e.target)},true);
async function igPollJobs(){
  const live=IG.jobs.filter(j=>!j.end);
  for(const j of live){
    try{
      const st=await api('/api/images/'+encodeURIComponent(j.host)+'/jobs/'+encodeURIComponent(j.id));
      j.st=st;
      // unknown = not queued and not in history (deleted from the queue, or the server restarted)
      j.unk=st.state==='unknown'?(j.unk||0)+1:0;
      if(j.unk>5)j.st=Object.assign({},st,{state:'lost',error:'ComfyUI no longer has this job: it was restarted, or the job was removed from its queue.'});
      if(['done','error','cancelled'].includes(st.state)||j.unk>5){j.end=Date.now();
        if(st.state==='error')toast('Generation failed: '+(st.error||'error'),'err');}
    }catch(e){j.fails=(j.fails||0)+1;if(j.fails>5){j.end=Date.now();j.st={state:'unknown',error:e.message,outputs:[]}}}
  }
  if(live.length){igRenderJobs();
    const left=IG.jobs.filter(j=>!j.end).length;
    $('#ig-status').textContent=left?left+' job'+(left>1?'s':'')+' in progress…':'Done';
    if(!left)igLoadHosts();
  }
}
setInterval(()=>{if(!document.hidden&&IG.jobs.some(j=>!j.end))poll('imgjobs',igPollJobs)},1000);
setInterval(()=>{if(document.hidden)return;const every=tab==='images'?5000:60000;
  if(Date.now()-IG.at>=every)poll('imghosts',igLoadHosts)},1000);
$('#ig-host').addEventListener('change',e=>{IG.host=e.target.value;localStorage.setItem('ic.img.host',IG.host);IG.wfs=null;IG.form=null;igRenderHost();igLoadWorkflows()});
$('#ig-wf').addEventListener('change',()=>igLoadForm());
$('#ig-wfref').addEventListener('click',async()=>{await igLoadWorkflows(null,true);if($('#ig-wf').value)igLoadForm(true)});
$('#ig-tplall').addEventListener('change',e=>{IG.tplAll=e.target.checked;igLoadWorkflows()});
$('#ig-form').addEventListener('click',e=>{
  const d=e.target.closest('[data-igdice]');if(!d)return;
  const el=$('#'+d.dataset.igdice);if(el)el.value=String(Math.floor(Math.random()*2**32));
});
function igSetImage(id,name){
  const el=$('#'+id);if(!el)return;el.value=name;
  const pv=$('[data-igprev="'+id+'"]');
  if(pv){const parts=String(name).split('/');pv.src=igViewUrl({filename:parts.pop(),subfolder:parts.join('/'),type:'input'});pv.classList.remove('hide')}
  IG.refTarget=id;
}
const igFieldIsVideo=id=>!!($('#'+id)&&$('#'+id).dataset.igtype==='video');
async function igUploadFile(id,f){
  const vid=igFieldIsVideo(id);
  if(vid?!/^video\//.test(f.type||'')&&!IG_VIDEO_RE.test(f.name||''):!/^image\//.test(f.type||''))return toast(f.name+' is not '+(vid?'a video':'an image'),'err');
  let name=vid?(IG_VIDEO_RE.test(f.name||'')?f.name:'upload-'+Date.now()+'.'+((f.type.split('/')[1]||'mp4').replace('quicktime','mov').replace('x-matroska','mkv')))
    :(f.name&&/\.(png|jpe?g|webp|gif|bmp)$/i.test(f.name)?f.name:'pasted-'+Date.now()+'.'+((f.type.split('/')[1]||'png').replace('jpeg','jpg')));
  name=name.replace(/[^A-Za-z0-9 _.()+-]/g,'_');
  if(vid)toast('Uploading '+name+' ('+(f.size/1048576).toFixed(1)+' MB)…','info');
  try{
    const r=await api(igU('/upload?filename='+encodeURIComponent(name)),{method:'POST',headers:{'Content-Type':f.type||'application/octet-stream'},body:f});
    igSetImage(id,r.name);toast((vid?'Input video set: ':'Reference image set: ')+r.name,'ok');
  }catch(err){toast('Upload failed: '+err.message,'err')}
}
async function igRefFrom(id,body,what){
  const el=$('#'+id);if(el)el.disabled=true;
  try{const r=await post(igU('/ref'),body);igSetImage(id,r.name);toast('Reference image set'+(what?' from '+what:''),'ok')}
  catch(err){toast('Could not use that image: '+err.message,'err',10000)}
  if(el)el.disabled=false;
}
const igIsUrl=s=>/^https?:\/\/\S+$/i.test(String(s||'').trim());
function igImageFieldIds(vid){return $$('#ig-form [data-igtype="'+(vid?'video':'image')+'"]').map(x=>x.id)}
function igTargetField(from,vid){
  const box=from&&from.closest&&from.closest('[data-igimg]');if(box)return box.dataset.igimg;
  const ids=igImageFieldIds(vid);if(IG.refTarget&&ids.includes(IG.refTarget))return IG.refTarget;
  return ids[0]||null;
}
$('#ig-form').addEventListener('change',async e=>{
  const up=e.target.dataset&&e.target.dataset.igup;
  if(up&&e.target.files[0]){await igUploadFile(up,e.target.files[0]);e.target.value='';return}
  if(e.target.dataset&&e.target.dataset.igtype==='image'&&igIsUrl(e.target.value))igRefFrom(e.target.id,{url:e.target.value.trim()},'URL');
});
$('#ig-form').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&e.target.dataset&&e.target.dataset.igtype==='image'&&igIsUrl(e.target.value)){e.preventDefault();e.target.blur()}
});
$('#ig-form').addEventListener('focusin',e=>{const id=igTargetField(e.target);if(id&&e.target.closest('[data-igimg]'))IG.refTarget=id});
// Paste an image (or an image URL) anywhere in the form: it goes to the focused image input, else the only/last-used one.
$('#ig-form').addEventListener('paste',e=>{
  const id=igTargetField(e.target);if(!id)return;
  const files=[...(e.clipboardData&&e.clipboardData.files||[])].filter(f=>igFieldIsVideo(id)?/^video\//.test(f.type):/^image\//.test(f.type));
  if(files.length){e.preventDefault();igUploadFile(id,files[0]);return}
  const t=(e.clipboardData&&e.clipboardData.getData('text'))||'';
  const inImg=e.target.dataset&&e.target.dataset.igtype==='image';
  if(igIsUrl(t)&&(inImg||!/^(INPUT|TEXTAREA)$/.test(e.target.tagName))){e.preventDefault();$('#'+id).value=t.trim();igRefFrom(id,{url:t.trim()},'URL')}
});
$('#ig-form').addEventListener('dragover',e=>{const b=e.target.closest('[data-igimg]');if(!b)return;e.preventDefault();b.classList.add('drop')});
$('#ig-form').addEventListener('dragleave',e=>{const b=e.target.closest('[data-igimg]');if(b)b.classList.remove('drop')});
$('#ig-form').addEventListener('drop',e=>{
  const b=e.target.closest('[data-igimg]');if(!b)return;e.preventDefault();b.classList.remove('drop');
  const f=[...(e.dataTransfer.files||[])].find(x=>b.dataset.igvideo?(/^video\//.test(x.type)||IG_VIDEO_RE.test(x.name)):/^image\//.test(x.type));
  if(f)return igUploadFile(b.dataset.igimg,f);
  const u=(e.dataTransfer.getData('text/uri-list')||e.dataTransfer.getData('text/plain')||'').split('\n')[0].trim();
  // dragged from this panel's own gallery: reuse the output directly instead of fetching the URL
  const m=u.match(/\/api\/images\/([^/]+)\/view\?(.*)$/);
  if(m&&decodeURIComponent(m[1])===IG.host){const q=new URLSearchParams(m[2]);return igRefFrom(b.dataset.igimg,{output:{filename:q.get('filename'),subfolder:q.get('subfolder')||'',type:q.get('type')||'output'}},'a recent render')}
  if(igIsUrl(u))igRefFrom(b.dataset.igimg,{url:u},'URL');
});
$('#ig-form').addEventListener('click',async e=>{
  const b=e.target.closest('[data-igrecent]');if(!b)return;
  IG.pickFor=b.dataset.igrecent;const g=$('#ig-pickgrid');g.innerHTML='<p class="hint">Loading…</p>';$('#ig-pickdlg').showModal();
  try{const r=await api(igU('/history?limit=60'));
    const wantVid=igFieldIsVideo(IG.pickFor);
    const shots=(r.items||[]).flatMap(it=>it.outputs.filter(o=>igIsVideo(o)===wantVid).map(o=>igShotHtml(IG.host,o,it.prompt_id,true)));
    g.innerHTML=shots.length?shots.join(''):'<p class="hint">No recent '+(wantVid?'videos':'images')+' on this server.</p>';
  }catch(err){g.innerHTML='<p class="hint" style="color:var(--err)">'+esc(err.message)+'</p>'}
});
function igPick(s){
  if(!s||!IG.pickFor)return;$('#ig-pickdlg').close();
  igRefFrom(IG.pickFor,{output:{filename:s.dataset.fn,subfolder:s.dataset.sub,type:s.dataset.type}},'a recent render');
}
$('#ig-pickgrid').addEventListener('click',e=>igPick(e.target.closest('[data-igpick]')));
$('#ig-pickgrid').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();igPick(e.target.closest('[data-igpick]'))}});
// Save as… / use as reference / delete on every rendered image
async function igSaveAs(s){
  const o={filename:s.dataset.fn,subfolder:s.dataset.sub,type:s.dataset.type},u=igViewFor(s.dataset.host,o);
  if(window.showSaveFilePicker){
    try{
      const ext=(o.filename.split('.').pop()||'png').toLowerCase(),mime=ext==='jpg'||ext==='jpeg'?'image/jpeg':'image/'+ext;
      const fh=await window.showSaveFilePicker({suggestedName:o.filename,types:[{description:'Image',accept:{[mime]:['.'+ext]}}]});
      const blob=await (await fetch(u)).blob();const w=await fh.createWritable();await w.write(blob);await w.close();
      toast('Saved '+fh.name,'ok');return;
    }catch(err){if(err&&err.name==='AbortError')return}
  }
  // No File System Access API (plain http, Safari, Firefox): a download the browser may ask to place.
  const a=document.createElement('a');a.href=igViewFor(s.dataset.host,o,true);a.download=o.filename;document.body.appendChild(a);a.click();a.remove();
}
async function igDeleteShot(s){
  const host=s.dataset.host;
  let caps={delete_files:true};try{caps=await api('/api/images/'+encodeURIComponent(host)+'/outputs/capabilities')}catch(_){}
  const msg=caps.delete_files?'Delete <code>'+esc(s.dataset.fn)+'</code> from the server\'s output folder? This cannot be undone.'
    :'This image server runs on another machine and ComfyUI has no delete API, so the file stays in its output folder. Remove this whole run from ComfyUI\'s history instead?';
  if(!await confirmDlg('Delete image',msg,caps.delete_files?'Delete':'Remove from history',true))return;
  s.classList.add('deleting');
  try{
    const r=await post('/api/images/'+encodeURIComponent(host)+'/outputs/delete',{items:[{filename:s.dataset.fn,subfolder:s.dataset.sub,type:s.dataset.type,prompt_id:s.dataset.pid}]});
    if(r.deleted.length||r.history_removed.length){
      IG.jobs.forEach(j=>{if(j.id===s.dataset.pid&&j.st&&j.st.outputs)j.st.outputs=j.st.outputs.filter(o=>o.filename!==s.dataset.fn||(o.subfolder||'')!==s.dataset.sub)});
      const grid=s.parentElement;s.remove();if(grid&&grid.classList.contains('ig-grid')&&!grid.children.length&&grid.closest('.ig-job'))grid.remove();
      toast(r.deleted.length?'Deleted '+r.deleted.join(', '):'Removed from history','ok');
    }else{s.classList.remove('deleting');toast('Nothing deleted: the file was not found','warn')}
  }catch(err){s.classList.remove('deleting');toast('Delete failed: '+err.message,'err')}
}
$('#ig-results').addEventListener('click',e=>{
  const b=e.target.closest('[data-igact]');if(!b)return;e.preventDefault();e.stopPropagation();
  const s=b.closest('.ig-shot'),act=b.dataset.igact;
  if(act==='save')igSaveAs(s);
  else if(act==='recall')pbRecall(s,false);
  else if(act==='pbsave')pbRecall(s,true);
  else if(act==='del')igDeleteShot(s);
  else if(act==='ref'){
    const vid=s.dataset.media==='video',id=igTargetField(null,vid);
    if(!id)return toast(vid?'This workflow has no video input. Pick a video-to-video workflow first.'
      :'This workflow has no image input. Pick an image-to-image, edit or image-to-video workflow first.','warn',8000);
    if(s.dataset.host!==IG.host)return toast('That image is on another server','warn');
    igRefFrom(id,{output:{filename:s.dataset.fn,subfolder:s.dataset.sub,type:s.dataset.type}},'a recent render');
  }
});
$('#ig-go').addEventListener('click',async()=>{
  const wf=$('#ig-wf').value;if(!wf||!IG.form)return;
  const b=$('#ig-go');b.disabled=true;$('#ig-status').textContent='Queueing…';
  const vals=igValues(),runs=Math.max(1,Math.min(8,parseInt($('#ig-runs').value,10)||1));
  const pf=(IG.form.fields||[]).find(f=>f.role==='positive'),nf=(IG.form.fields||[]).find(f=>f.role==='negative');
  const label=(pf&&vals[pf.key]?String(vals[pf.key]):$('#ig-wf').selectedOptions[0].textContent).slice(0,140);
  // __wildcards__ / {a|b}: expand in the browser, a fresh pick for every run
  const textKeys=(IG.form.fields||[]).filter(f=>f.type==='text'||f.type==='string').map(f=>f.key).filter(k=>pbHasTokens(vals[k]));
  if(textKeys.length&&!PB.loaded)await pbLoad();
  const wild=pbWild(),missing=new Set();
  const expand=()=>{const v=Object.assign({},vals);textKeys.forEach(k=>{const x=pbExpand(v[k],wild);x.missing.forEach(m=>missing.add(m));v[k]=x.text});return v};
  try{
    let r;
    if(textKeys.length){
      r={jobs:[]};
      for(let i=0;i<runs;i++){const v=expand(),x=await post(igU('/generate'),{workflow:wf,values:v,runs:1,randomize_seed:$('#ig-rand').checked});
        x.jobs.forEach(j=>{j.label=(pf&&v[pf.key]?String(v[pf.key]):label).slice(0,140)});r.jobs.push(...x.jobs)}
      if(missing.size)toast('Unknown wildcard'+(missing.size>1?'s':'')+' left as text: '+[...missing].map(n=>'__'+n+'__').join(', '),'warn',8000);
    }else r=await post(igU('/generate'),{workflow:wf,values:vals,runs:runs,randomize_seed:$('#ig-rand').checked});
    if(pf)pbRecord(String(vals[pf.key]||''),nf?String(vals[nf.key]||''):'');
    const now=Date.now();
    r.jobs.forEach(j=>IG.jobs.unshift({id:j.prompt_id,host:IG.host,t0:now,label:j.label||label,seed:Object.values(j.seeds||{})[0],st:{state:'queued',outputs:[]}}));
    IG.jobs=IG.jobs.slice(0,40);
    // show the seed that was used, so a good image can be reproduced with the toggle off
    const sf=(IG.form.fields||[]).filter(f=>f.role==='seed'),last=r.jobs[r.jobs.length-1];
    sf.forEach(f=>{const el=$('[data-igkey="'+f.key+'"]');if(el&&last.seeds&&last.seeds[f.key]!=null)el.value=last.seeds[f.key]});
    igValues();igRenderJobs();$('#ig-status').textContent='Queued '+r.jobs.length+' job'+(r.jobs.length>1?'s':'');
  }catch(e){$('#ig-status').textContent='';toast('Generate failed: '+e.message,'err',15000)}
  b.disabled=false;
});
async function igCancelJob(j){
  try{await post('/api/images/'+encodeURIComponent(j.host)+'/interrupt?prompt_id='+encodeURIComponent(j.id),{})}catch(_){}
}
$('#ig-cancel').addEventListener('click',async()=>{
  const live=IG.jobs.filter(j=>!j.end);
  if(live.length>1&&!await confirmDlg('Cancel all jobs','Cancel all <b>'+live.length+'</b> queued and running jobs? Use × on a job to cancel just that one.','Cancel all',true))return;
  for(const j of live)await igCancelJob(j);
  toast('Cancel sent for '+live.length+' job'+(live.length>1?'s':''),'info');
  poll('imgjobs',igPollJobs);
});
$('#ig-results').addEventListener('click',async e=>{
  const b=e.target.closest('[data-igcancel]');if(!b)return;
  const j=IG.jobs.find(x=>x.id===b.dataset.igcancel);if(!j||j.end)return;
  b.disabled=true;await igCancelJob(j);toast('Cancel sent','info');poll('imgjobs',igPollJobs);
});
const IG_STUCK_VRAM=2*1073741824;      // still in use after /free: ComfyUI is holding it
async function igRestartComfy(r){
  const why='Unloading models left <b>'+igGiB(r.vram_used)+'</b> of VRAM in use. On this ROCm setup ComfyUI keeps that memory until its process exits.';
  if(r.busy){
    // ComfyUI keeps its queue in memory: restarting now would drop every queued render
    if(!await confirmDlg('Restart ComfyUI after the queue',why
      +'<br><b>'+r.busy+' job'+(r.busy>1?'s are':' is')+' queued or running.</b> Restart <code>'+esc(r.unit)+'</code> as soon as the queue is empty? Nothing queued is lost.',
      'Restart when idle'))return;
    try{await post(igU('/restart'),{when_idle:true});toast('ComfyUI will restart once its queue is empty','ok',8000)}
    catch(e){toast('Could not schedule the restart: '+e.message,'err',10000)}
    return;
  }
  if(!await confirmDlg('Restart ComfyUI',why
    +'<br>Restart <code>'+esc(r.unit)+'</code> to release it? It is back in about 10 seconds; the next render reloads its model.','Restart',true))return;
  toast('Restarting '+r.unit+'…','info');
  try{const x=await post(igU('/restart'),{});toast('ComfyUI restarted: '+igGiB(x.vram_used)+' in use'+(x.freed?', '+igGiB(x.freed)+' released':''),'ok',8000)}
  catch(e){toast('Restart failed: '+e.message,'err',10000)}
  setTimeout(igLoadHosts,1000);
}
$('#ig-free').addEventListener('click',async()=>{
  const b=$('#ig-free');b.disabled=true;b.textContent='Freeing…';
  try{
    const r=await post(igU('/free'),{unload_models:true,free_memory:true});
    if(r.vram_used==null)toast('Models unloaded','ok');
    else if(r.vram_used>IG_STUCK_VRAM&&r.unit){toast('Unloaded, but '+igGiB(r.vram_used)+' is still held by ComfyUI','warn',8000);await igRestartComfy(r)}
    else if(r.vram_used>IG_STUCK_VRAM)toast('Unloaded, but '+igGiB(r.vram_used)+' is still in use. ComfyUI only returns it when restarted; restart it on its machine.','warn',12000);
    else toast('VRAM freed: '+igGiB(r.vram_used)+' in use'+(r.freed?' ('+igGiB(r.freed)+' released)':''),'ok');
    setTimeout(igLoadHosts,1500);
  }catch(e){toast('Free VRAM failed: '+e.message,'err')}
  b.disabled=false;b.textContent='Free VRAM';
});
$('#ig-histref').addEventListener('click',async()=>{
  const b=$('#ig-histref');b.disabled=true;
  try{
    const r=await api(igU('/history?limit=24'));
    const box=$('#ig-results'),a1=igIsA1(igHost());
    box.innerHTML=(r.items||[]).length?'<p class="hint" style="margin:0 0 8px">'+(a1?'Recent images the panel saved for ':'Recent on ')+esc((igHost()||{}).name||'')+(a1?'':' (includes runs started in ComfyUI)')+'. <a href="#" id="ig-backjobs">Back to this session</a></p><div class="ig-grid">'
      +r.items.flatMap(it=>it.outputs.map(o=>igShotHtml(IG.host,o,it.prompt_id))).join('')+'</div>'
      :'<p class="hint">No image outputs yet.</p>';
    const back=$('#ig-backjobs');if(back)back.addEventListener('click',ev=>{ev.preventDefault();igRenderJobs()});
  }catch(e){toast('History failed: '+e.message,'err')}
  b.disabled=false;
});
$('#ig-import').addEventListener('change',async e=>{
  const f=e.target.files[0];e.target.value='';if(!f||!IG.host)return;
  let wf;try{wf=JSON.parse(await f.text())}catch(_){return toast(f.name+' is not valid JSON','err')}
  const name=f.name.replace(/\.json$/i,'').replace(/[^A-Za-z0-9 _.()+-]/g,'_').replace(/^[^A-Za-z0-9]+/,'').slice(0,96)||'workflow';
  try{const r=await post(igU('/import'),{name:name,workflow:wf});toast('Imported '+name+' · '+r.fields+' inputs','ok');await igLoadWorkflows(r.id)}
  catch(err){toast('Import failed: '+err.message,'err',15000)}
});
$('#ig-wfdel').addEventListener('click',async()=>{
  const wf=$('#ig-wf').value;if(!wf.startsWith('panel:'))return;const name=wf.slice(6);
  if(!await confirmDlg('Delete workflow','Delete the imported workflow <b>'+esc(name)+'</b> from the panel? ComfyUI is not touched.','Delete',true))return;
  try{await api(igU('/workflows/'+encodeURIComponent(name)),{method:'DELETE'});toast('Deleted '+name,'ok');igLoadWorkflows('')}
  catch(e){toast('Delete failed: '+e.message,'err')}
});
function igKindUi(){
  const a1=$('#ig-kind').value==='a1111';
  $('#ig-authf').classList.toggle('hide',!a1);$('#ig-prevf').classList.toggle('hide',a1);
  $('#ig-url').placeholder=a1?'e.g. http://192.168.1.50:7860':'e.g. http://192.168.1.50:8188';
  $('#ig-kindhint').innerHTML=a1?'Start the server with <code>--api</code> (and <code>--listen</code> for another machine). Works with AUTOMATIC1111, Forge and SD.Next.'
    :'ComfyUI must listen on an address the panel can reach (<code>--listen 0.0.0.0</code> for another machine).';
}
function igOpenDlg(h){
  IG.edit=h||null;
  $('#ig-dlgtitle').textContent=h?'Edit '+h.name:'Add image server';
  $('#ig-name').value=h?h.name:'';$('#ig-url').value=h?h.base_url:'';$('#ig-enabled').checked=h?!!h.enabled:true;
  $('#ig-kind').value=h?h.kind:'comfyui';$('#ig-auth').value='';
  $('#ig-auth').placeholder=h&&h.has_auth?'(saved: leave blank to keep)':'user:password (optional)';
  $('#ig-previews').checked=h?h.previews!==false:true;
  $('#ig-hdel').classList.toggle('hide',!h);$('#ig-testres').textContent='';igKindUi();
  $('#igdlg').showModal();$('#ig-url').focus();
}
$('#ig-kind').addEventListener('change',igKindUi);
$('#ig-add').addEventListener('click',()=>igOpenDlg(null));
$('#ig-edit').addEventListener('click',()=>igOpenDlg(igHost()));
$('#ig-test').addEventListener('click',async()=>{
  const box=$('#ig-testres'),url=$('#ig-url').value.trim();if(!url){box.textContent='Enter a base URL first.';return}
  box.textContent='Testing…';
  const body={base_url:url,kind:$('#ig-kind').value};
  if($('#ig-auth').value.trim())body.auth=$('#ig-auth').value.trim();else if(IG.edit)body.id=IG.edit.id;
  try{const r=await post('/api/images/test',body);
    box.innerHTML=r.reachable?'<span style="color:var(--success)">Reachable</span> · '+(r.checkpoint?'checkpoint '+esc(r.checkpoint):'ComfyUI '+esc(r.version||'?'))+' · '+esc(r.latency_ms)+' ms'
      +((r.devices||[]).length?' · '+esc(r.devices.map(d=>igDev(d.name)+' '+igGiB(d.vram_free)+' free').join(', ')):'')
      :'<span style="color:var(--err)">Unreachable: '+esc(r.error||'no answer')+'</span>';
  }catch(e){box.innerHTML='<span style="color:var(--err)">'+esc(e.message)+'</span>'}
});
$('#ig-hform').addEventListener('submit',async e=>{
  e.preventDefault();
  const b={name:$('#ig-name').value.trim(),base_url:$('#ig-url').value.trim(),enabled:$('#ig-enabled').checked,
    kind:$('#ig-kind').value,previews:$('#ig-previews').checked};
  if($('#ig-auth').value.trim())b.auth=$('#ig-auth').value.trim();
  try{
    const r=IG.edit?await api('/api/images/'+encodeURIComponent(IG.edit.id),{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)})
      :await post('/api/images',b);
    $('#igdlg').close();toast('Saved '+r.name,'ok');
    IG.host=r.id;localStorage.setItem('ic.img.host',r.id);IG.wfs=null;IG.form=null;await igLoadHosts();
    const st=((IG.hosts||[]).find(x=>x.id===r.id)||{}).status||{};
    if(r.enabled!==false&&st.reachable===false)toast('Saved, but '+r.name+' is not answering: '+(st.error||'no answer'),'warn',9000);
    igLoadWorkflows();
  }catch(err){toast('Save failed: '+err.message,'err')}
});
$('#ig-hdel').addEventListener('click',async()=>{
  const h=IG.edit;if(!h)return;
  if(!await confirmDlg('Remove image server','Remove <b>'+esc(h.name)+'</b> from the panel? The server itself is not touched.','Remove',true))return;
  try{await api('/api/images/'+encodeURIComponent(h.id),{method:'DELETE'});$('#igdlg').close();IG.host=null;IG.wfs=null;IG.form=null;toast('Removed '+h.name,'ok');igLoadHosts()}
  catch(e){toast('Remove failed: '+e.message,'err')}
});
/* ==== end feature:images ==== */

/* ============================== boot ============================== */
setTab(localStorage.getItem('ic.tab')||'home');
loadModels().then(()=>{pollStatus(true);pollTelemetry();}).catch(e=>toast('Panel load failed: '+e.message,'err'));
loadChatList();
(async()=>{const s=localStorage.getItem('ic.cid');
  if(!s||!(await openChat(s,true))){localStorage.removeItem('ic.cid');emptyThread()}})();
refreshVitals();loadModelHost();loadAvalon();loadAvalonAccess();loadMaya();pollDownloads();loadBenchmarks();loadEval();drawChatTarget();loadStrata();loadStrataPresets();loadSetup();loadAgentStatus();
addHelp();
qsPollJob();
rtInit();
lgInit();
loadRemote();loadRemoteRpc();
$('#footnote').textContent='live telemetry active · polling pauses when tab is hidden';
rqInit();

// ==================== prompt bank (Images) ====================
// Saved prompts, __wildcards__ and {a|b} choices, a recent-prompt log, slash quick insert,
// hover previews, tags, bulk edit, import/export. Data lives panel-side (/api/prompts).
const PB={entries:[],recent:[],tags:[],tab:'prompt',q:'',tagSel:new Set(),sort:localStorage.getItem('ic.pb.sort')||'smart',
  view:localStorage.getItem('ic.pb.view')||'list',sel:new Set(),cur:-1,edit:null,target:null,loaded:false,pop:null,used:null};
const pbApi=(u,m,b)=>api('/api/prompts'+u,{method:m,headers:{'Content-Type':'application/json'},body:b==null?undefined:JSON.stringify(b)});
async function pbLoad(){
  try{const r=await api('/api/prompts');PB.entries=r.entries||[];PB.recent=r.recent||[];PB.tags=r.tags||[];PB.loaded=true}
  catch(e){toast('Prompt bank: '+e.message,'err');return}
  if($('#pbdlg').open)pbRender();
}
const pbWild=()=>{const m={};PB.entries.forEach(e=>{if(e.kind==='wildcard')m[e.name.toLowerCase()]=e.body.split('\n').map(s=>s.trim()).filter(s=>s&&!s.startsWith('#'))});return m};
const PB_TOKEN_RE=/__([A-Za-z0-9_.-]+)__|\{[^{}]*\|[^{}]*\}/;
function pbExpand(text,wild){
  // wildcards may contain wildcards and choices: expand until stable (bounded)
  let s=String(text||''),missing=new Set();wild=wild||pbWild();
  for(let i=0;i<12&&PB_TOKEN_RE.test(s);i++){
    s=s.replace(/__([A-Za-z0-9_.-]+)__/g,(m,n)=>{const o=wild[n.toLowerCase()];if(!o||!o.length){missing.add(n);return '\u0000'+n+'\u0000'}return o[Math.floor(Math.random()*o.length)]});
    s=s.replace(/\{([^{}]*\|[^{}]*)\}/g,(m,inner)=>{const o=inner.split('|');return o[Math.floor(Math.random()*o.length)]});
  }
  return {text:s.replace(/\u0000([^\u0000]*)\u0000/g,'__$1__'),missing:[...missing]};
}
const pbHasTokens=t=>PB_TOKEN_RE.test(String(t||''));
const pbAgo=ts=>{if(!ts)return '';const s=(Date.now()-ts)/1000;return s<60?'now':s<3600?Math.floor(s/60)+'m':s<86400?Math.floor(s/3600)+'h':Math.floor(s/86400)+'d'};
const pbThumbUrl=t=>t&&t.host&&t.filename?igViewFor(t.host,t):'';
// --- the form's prompt fields
function pbFields(){
  const fs=(IG.form&&IG.form.fields)||[];
  const el=f=>f&&$('[data-igkey="'+f.key+'"]');
  return {pos:el(fs.find(f=>f.role==='positive')),neg:el(fs.find(f=>f.role==='negative'))};
}
function pbTargetEl(){
  const t=PB.target&&document.getElementById(PB.target);
  return t&&t.isConnected?t:pbFields().pos;
}
function pbApply(e,mode){
  // mode: replace | append ; e: {body, negative, id?}
  const f=pbFields(),t=pbTargetEl();
  if(!t)return toast('Pick a workflow with a prompt box first','warn');
  if(mode==='append'&&t.value.trim())t.value=t.value.replace(/[\s,]*$/,'')+', '+e.body;else t.value=e.body;
  if(e.negative&&f.neg&&t!==f.neg&&(mode!=='append'||!f.neg.value.trim()))f.neg.value=e.negative;
  t.dispatchEvent(new Event('input',{bubbles:true}));
  if(e.id){PB.used=e.id;pbApi('/'+e.id+'/use','POST',{workflow:$('#ig-wf').value||''}).then(x=>{const i=PB.entries.findIndex(y=>y.id===x.id);if(i>=0)PB.entries[i]=x}).catch(()=>{})}
  igValues();t.focus();
}
// --- list
function pbItems(){
  const q=PB.q.trim().toLowerCase(),terms=q?q.split(/\s+/):[];
  if(PB.tab==='recent'){
    return PB.recent.map((r,i)=>Object.assign({rid:i,kind:'recent',name:r.body.split(/[,.\n]/)[0].slice(0,60)},r))
      .filter(r=>terms.every(t=>(r.body+' '+(r.negative||'')+' '+(r.workflow||'')).toLowerCase().includes(t)));
  }
  let xs=PB.entries.filter(e=>e.kind===PB.tab);
  if(PB.tagSel.size)xs=xs.filter(e=>[...PB.tagSel].every(t=>(e.tags||[]).includes(t)));
  if(terms.length)xs=xs.filter(e=>{const h=(e.name+' '+e.body+' '+(e.negative||'')+' '+(e.notes||'')+' '+(e.tags||[]).map(t=>'#'+t).join(' ')).toLowerCase();return terms.every(t=>h.includes(t))});
  const by={smart:(a,b)=>(b.starred-a.starred)||((b.last_used||b.updated||0)-(a.last_used||a.updated||0)),
    uses:(a,b)=>(b.uses||0)-(a.uses||0)||a.name.localeCompare(b.name),new:(a,b)=>(b.created||0)-(a.created||0),name:(a,b)=>a.name.localeCompare(b.name)};
  // name matches first when searching
  return xs.sort((a,b)=>(terms.length?(+b.name.toLowerCase().includes(terms[0]))-(+a.name.toLowerCase().includes(terms[0])):0)||by[PB.sort](a,b));
}
// selection key: the entry id, or "r<ts>" for a Recent item (stable while the list shifts)
const pbSelKey=e=>e.kind==='recent'?'r'+e.ts:e.id;
function pbRowHtml(e,i){
  const rec=e.kind==='recent',id=rec?'r'+e.rid:e.id,th=pbThumbUrl(e.thumb);
  const tags=(e.tags||[]).slice(0,4).map(t=>'<span class="pb-chip">#'+esc(t)+'</span>').join('');
  const wc=e.kind==='wildcard'?e.body.split('\n').filter(s=>s.trim()&&!s.trim().startsWith('#')).length+' options':'';
  const act=rec?'<button type="button" data-pba="ins" title="Insert (Enter)">↵</button><button type="button" data-pba="add" title="Append to the prompt (Shift+click)">＋</button><button type="button" data-pba="save" title="Save to the bank">★</button>'
    :e.kind==='wildcard'?'<button type="button" data-pba="token" title="Insert __'+esc(e.name)+'__ at the cursor">↵</button><button type="button" data-pba="edit" title="Edit">✎</button><button type="button" data-pba="dup" title="Duplicate">⧉</button><button type="button" class="pb-del" data-pba="del" title="Delete">🗑</button>'
    :'<button type="button" data-pba="ins" title="Insert, replacing the prompt (Enter)">↵</button><button type="button" data-pba="add" title="Append to the prompt (Shift+click)">＋</button><button type="button" data-pba="edit" title="Edit">✎</button><button type="button" data-pba="dup" title="Duplicate">⧉</button><button type="button" class="pb-del" data-pba="del" title="Delete">🗑</button>';
  const sk=pbSelKey(e);
  return '<div class="pb-row'+(i===PB.cur?' sel':'')+(PB.sel.has(sk)?' picked':'')+'" role="option" data-pbid="'+esc(id)+'" data-pbi="'+i+'">'
    +'<input type="checkbox" data-pbchk aria-label="Select"'+(PB.sel.has(sk)?' checked':'')+'>'
    +(rec?'<span></span>':'<button type="button" class="pb-star'+(e.starred?' on':'')+'" data-pba="star" title="Star">'+(e.starred?'★':'☆')+'</button>')
    +(th?(IG_VIDEO_RE.test(e.thumb.filename)?'<video class="pb-th" src="'+esc(th)+'#t=0.1" muted preload="metadata"></video>':'<img class="pb-th" src="'+esc(th)+'" alt="" loading="lazy">'):'<span class="pb-th none">'+(e.kind==='wildcard'?'__':rec?'⟲':'¶')+'</span>')
    +'<span class="pb-name">'+esc(e.kind==='wildcard'?'__'+e.name+'__':e.name)+'</span>'
    +'<span class="pb-body">'+esc(e.kind==='wildcard'?e.body.split('\n').filter(s=>s.trim()).join(' · '):e.body)+'</span>'
    +'<span class="pb-meta">'+tags+(wc?'<span class="pb-chip">'+wc+'</span>':'')+'<span class="pb-uses" title="'+(rec?'generated':'times used')+'">'+(rec?pbAgo(e.ts):(e.uses?e.uses+'×':''))+'</span><span class="pb-act">'+act+'</span></span></div>';
}
function pbRender(){
  const items=pbItems();PB.items=items;
  if(PB.cur>=items.length)PB.cur=items.length-1;
  $$('[data-pbtab]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.pbtab===PB.tab)));
  $('#pb-n-prompt').textContent=PB.entries.filter(e=>e.kind==='prompt').length||'';
  $('#pb-n-wildcard').textContent=PB.entries.filter(e=>e.kind==='wildcard').length||'';
  $('#pb-n-recent').textContent=PB.recent.length||'';
  $('#pb-sort').value=PB.sort;$('#pb-sort').disabled=PB.tab==='recent';
  $('#pb-view').textContent=PB.view==='cards'?'≡':'▦';$('#pb-view').title=PB.view==='cards'?'Compact list':'Cards with thumbnails';
  const tagCounts={};PB.entries.filter(e=>e.kind===PB.tab).forEach(e=>(e.tags||[]).forEach(t=>tagCounts[t]=(tagCounts[t]||0)+1));
  const tags=Object.entries(tagCounts).sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0]));
  $('#pb-tags').innerHTML=PB.tab==='recent'||!tags.length?'':tags.map(([t,n])=>'<button type="button" class="pb-tag" data-pbtag="'+esc(t)+'" aria-pressed="'+PB.tagSel.has(t)+'">#'+esc(t)+'<i>'+n+'</i></button>').join('')
    +(PB.tagSel.size?'<button type="button" class="pb-tag" data-pbtag="">clear</button>':'');
  $('#pb-taglist').innerHTML=PB.tags.map(t=>'<option value="'+esc(t[0])+'">').join('');
  const L=$('#pb-list');L.classList.toggle('cards',PB.view==='cards'&&PB.tab!=='recent');
  const empty=PB.tab==='recent'?'Nothing generated yet. Prompts you generate with appear here, so a good one can be starred later.'
    :PB.tab==='wildcard'?'No wildcards yet. A wildcard is a list (one option per line) used as <code>__name__</code>: every run picks a random line.<br><br><button type="button" class="btn sm" data-pba="new">+ New wildcard</button> <button type="button" class="btn sm" data-pba="starter">Add starter wildcards</button>'
    :PB.q||PB.tagSel.size?'No match.':'No saved prompts yet. Save the current prompt, star one from Recent, or import a JSON file.<br><br><button type="button" class="btn sm" data-pba="new">+ New prompt</button> <button type="button" class="btn sm" data-pba="savecur">Save the current prompt</button>';
  L.innerHTML=items.length?items.map(pbRowHtml).join(''):'<div class="pb-empty">'+empty+'</div>';
  const n=PB.sel.size,rec=PB.tab==='recent';$('#pb-bulk').classList.toggle('hide',!n);$('#pb-bulkn').textContent=n+' selected';
  $$('#pb-bulk .pb-entonly').forEach(b=>b.classList.toggle('hide',rec));
  const keys=items.map(pbSelKey),on=keys.filter(k=>PB.sel.has(k)).length,sa=$('#pb-selall');
  $('#pb-selrow').classList.toggle('hide',!items.length);
  sa.checked=!!keys.length&&on===keys.length;sa.indeterminate=on>0&&on<keys.length;
  $('#pb-selall-l').textContent=on&&on===keys.length?'All '+keys.length+' selected':'Select all '+keys.length+(PB.q||PB.tagSel.size?' shown':'');
}
function pbResetFilters(){PB.q='';$('#pb-q').value='';PB.tagSel.clear();PB.sel.clear();PB.cur=0}
async function pbOpen(target){
  if(target)PB.target=target;
  if(!$('#pbdlg').open)pbResetFilters();
  pbShowList();
  $('#pbdlg').showModal();
  if(!PB.loaded)await pbLoad();else pbLoad();
  pbRender();setTimeout(()=>$('#pb-q').focus(),30);
}
function pbShowList(){$('#pb-edit').classList.add('hide');$('#pb-list').classList.remove('hide');PB.edit=null}
function pbEntryOf(row){
  const id=row&&row.dataset.pbid;if(!id)return null;
  return id[0]==='r'&&!PB.entries.some(e=>e.id===id)?Object.assign({kind:'recent'},PB.recent[+id.slice(1)]):PB.entries.find(e=>e.id===id);
}
// --- editor
function pbEditOpen(e,preset){
  const kind=(e&&e.kind)||(preset&&preset.kind)||(PB.tab==='wildcard'?'wildcard':'prompt');
  PB.edit={id:e&&e.id||null,kind,thumb:(e&&e.thumb)||(preset&&preset.thumb)||null};
  const v=Object.assign({},preset||{},e||{});
  $('#pb-e-name').value=v.name||'';$('#pb-e-tags').value=(v.tags||[]).join(', ');
  $('#pb-e-body').value=v.body||'';$('#pb-e-neg').value=v.negative||'';$('#pb-e-notes').value=v.notes||'';$('#pb-e-star').checked=!!v.starred;
  $('#pb-e-bodylbl').textContent=kind==='wildcard'?'Options (one per line; lines starting with # are ignored)':'Prompt';
  $('#pb-e-bodyhint').innerHTML=kind==='wildcard'?'Use it in a prompt as <code>__'+esc(v.name||'name')+'__</code>. Options may themselves contain <code>__other__</code> or <code>{a|b}</code>.'
    :'<code>__name__</code> picks a random line of a wildcard and <code>{a|b|c}</code> a random choice, fresh for every run.';
  $$('.pb-e-neg,.pb-e-thumbf').forEach(x=>x.classList.toggle('hide',kind==='wildcard'));
  pbEditThumb();$('#pb-e-msg').textContent='';
  $('#pb-list').classList.add('hide');$('#pb-edit').classList.remove('hide');$('#pb-e-name').focus();
}
function pbEditThumb(){
  const t=PB.edit&&PB.edit.thumb,u=pbThumbUrl(t);
  $('#pb-e-thumb').innerHTML=u?'<img src="'+esc(u)+'" alt=""><button type="button" class="btn xs" id="pb-e-unthumb">Remove</button>'
    :'<span class="hint">Use ★ on a generated image to save its prompt with the image as thumbnail.</span>';
}
$('#pb-e-thumb').addEventListener('click',e=>{if(e.target.id==='pb-e-unthumb'){PB.edit.thumb=null;PB.edit.clearThumb=true;pbEditThumb()}});
$('#pb-e-try').addEventListener('click',()=>{
  const body=$('#pb-e-body').value;
  if(PB.edit.kind==='wildcard'){const o=body.split('\n').map(s=>s.trim()).filter(s=>s&&!s.startsWith('#'));$('#pb-e-msg').textContent=o.length?'→ '+pbExpand(o[Math.floor(Math.random()*o.length)]).text:'no options';return}
  const x=pbExpand(body);$('#pb-e-msg').textContent=(pbHasTokens(body)?'→ '+x.text.slice(0,300):'No wildcards or {a|b} choices in this prompt.')+(x.missing.length?'  (unknown: '+x.missing.map(n=>'__'+n+'__').join(', ')+')':'');
});
$('#pb-e-cancel').addEventListener('click',()=>{pbShowList();pbRender()});
$('#pb-edit').addEventListener('submit',async ev=>{
  ev.preventDefault();
  const E=PB.edit,b={kind:E.kind,name:$('#pb-e-name').value.trim(),body:$('#pb-e-body').value,negative:$('#pb-e-neg').value,
    tags:$('#pb-e-tags').value.split(',').map(s=>s.trim()).filter(Boolean),notes:$('#pb-e-notes').value,starred:$('#pb-e-star').checked};
  if(E.thumb)b.thumb=E.thumb;else if(E.clearThumb)b.clear_thumb=true;
  try{
    const x=E.id?await pbApi('/'+E.id,'PUT',b):await pbApi('','POST',b);
    const i=PB.entries.findIndex(y=>y.id===x.id);if(i>=0)PB.entries[i]=x;else PB.entries.push(x);
    toast((E.id?'Saved ':'Added ')+x.name,'ok');PB.tab=x.kind;
    // make sure the entry just saved is visible and selected
    if(!E.id||!pbItems().some(y=>y.id===x.id))pbResetFilters();
    pbShowList();pbRender();PB.cur=Math.max(0,(PB.items||[]).findIndex(y=>y.id===x.id));pbRender();pbLoad();
  }catch(err){$('#pb-e-msg').textContent=err.message}
});
// --- list interactions
$('#pb-list').addEventListener('click',async ev=>{
  const btn=ev.target.closest('[data-pba]'),row=ev.target.closest('.pb-row');
  if(ev.target.matches('[data-pbchk]')){
    const i=+row.dataset.pbi,on=ev.target.checked,its=PB.items||[];
    // Shift+click: the whole range from the last box clicked takes this box's state
    const lo=ev.shiftKey&&PB.anchor!=null?Math.min(PB.anchor,i):i,hi=ev.shiftKey&&PB.anchor!=null?Math.max(PB.anchor,i):i;
    for(let k=lo;k<=hi&&k<its.length;k++){const key=pbSelKey(its[k]);on?PB.sel.add(key):PB.sel.delete(key)}
    PB.anchor=i;pbRender();return}
  const a=btn?btn.dataset.pba:(row?(ev.shiftKey?'add':'ins'):null);if(!a)return;
  if(a==='new')return pbEditOpen(null);
  if(a==='savecur')return pbSaveCurrent();
  if(a==='starter')return pbStarter();
  const e=pbEntryOf(row);if(!e)return;
  if(a==='ins'||a==='add'){if(e.kind==='wildcard')return pbInsertToken('__'+e.name+'__');pbApply(e,a==='ins'?'replace':'append');$('#pbdlg').close();toast('Inserted '+(e.kind==='recent'?'a recent prompt':e.name),'ok');return}
  if(a==='token'){pbInsertToken('__'+e.name+'__');return}
  if(a==='edit')return pbEditOpen(e);
  if(a==='dup')return pbEditOpen(null,Object.assign({},e,{name:e.name+(e.kind==='wildcard'?'_copy':' (copy)'),id:null,starred:false}));
  if(a==='save')return pbEditOpen(null,{kind:'prompt',name:e.name,body:e.body,negative:e.negative,tags:[]});
  if(a==='star'){try{const x=await pbApi('/'+e.id,'PUT',{starred:!e.starred});Object.assign(e,x);pbRender()}catch(err){toast(err.message,'err')}return}
  if(a==='del'){
    if(!await confirmDlg('Delete '+(e.kind==='wildcard'?'wildcard':'prompt'),'Delete <b>'+esc(e.name)+'</b> from the prompt bank?','Delete',true))return;
    try{await pbApi('/'+e.id,'DELETE');PB.entries=PB.entries.filter(x=>x.id!==e.id);PB.sel.delete(e.id);pbRender()}catch(err){toast(err.message,'err')}
  }
});
function pbInsertToken(tok){
  const t=pbTargetEl();if(!t)return toast('Pick a workflow with a prompt box first','warn');
  const s=t.selectionStart??t.value.length,en=t.selectionEnd??s;
  const pre=t.value.slice(0,s),sep=pre&&!/[\s,(]$/.test(pre)?', ':'';
  t.value=pre+sep+tok+t.value.slice(en);t.selectionStart=t.selectionEnd=(pre+sep+tok).length;
  igValues();$('#pbdlg').open&&$('#pbdlg').close();t.focus();toast('Inserted '+tok+': each run picks a random option','ok');
}
$('#pb-tags').addEventListener('click',e=>{const b=e.target.closest('[data-pbtag]');if(!b)return;const t=b.dataset.pbtag;
  if(!t)PB.tagSel.clear();else PB.tagSel.has(t)?PB.tagSel.delete(t):PB.tagSel.add(t);PB.cur=0;pbRender()});
$$('[data-pbtab]').forEach(b=>b.addEventListener('click',()=>{PB.tab=b.dataset.pbtab;PB.tagSel.clear();PB.sel.clear();PB.anchor=null;PB.cur=0;pbShowList();pbRender()}));
$('#pb-q').addEventListener('input',e=>{PB.q=e.target.value;PB.cur=0;pbRender()});
$('#pb-sort').addEventListener('change',e=>{PB.sort=e.target.value;localStorage.setItem('ic.pb.sort',PB.sort);pbRender()});
$('#pb-view').addEventListener('click',()=>{PB.view=PB.view==='cards'?'list':'cards';localStorage.setItem('ic.pb.view',PB.view);pbRender()});
$('#pb-new').addEventListener('click',()=>pbEditOpen(null,PB.tab==='recent'?{kind:'prompt'}:null));
$('#pb-selall').addEventListener('change',e=>{
  const keys=(PB.items||[]).map(pbSelKey);
  if(e.target.checked)keys.forEach(k=>PB.sel.add(k));else keys.forEach(k=>PB.sel.delete(k));
  PB.anchor=null;pbRender();
});
$('#pb-bulk').addEventListener('click',async e=>{
  const b=e.target.closest('[data-pbbulk]');if(!b)return;const a=b.dataset.pbbulk,ids=[...PB.sel];
  if(a==='none'){PB.sel.clear();PB.anchor=null;return pbRender()}
  if(PB.tab==='recent'){
    if(a!=='delete')return;
    if(!await confirmDlg('Delete '+ids.length+' recent prompt'+(ids.length>1?'s':''),'Remove them from the Recent list? Saved prompts are not affected.','Delete',true))return;
    try{const r=await pbApi('/recent/delete','POST',{ts:ids.map(k=>+k.slice(1))});toast(r.count+' removed','ok');PB.sel.clear();PB.anchor=null;await pbLoad();pbRender()}catch(err){toast(err.message,'err')}
    return;
  }
  let tag='';
  if(a==='tag'||a==='untag'){tag=await pbAsk(a==='tag'?'Add tag to '+ids.length+' item(s)':'Remove tag from '+ids.length+' item(s)');if(!tag)return}
  if(a==='delete'&&!await confirmDlg('Delete '+ids.length+' item(s)','Delete the selected prompts and wildcards from the bank?','Delete',true))return;
  try{const r=await pbApi('/bulk','POST',{ids,action:a,tag});toast(r.count+(a==='delete'?' deleted':' updated'),'ok');if(a==='delete'){PB.sel.clear();PB.anchor=null}await pbLoad();pbRender()}catch(err){toast(err.message,'err')}
});
function pbAsk(title){
  // tiny inline text box inside the bulk bar (no native browser dialogs)
  return new Promise(res=>{
    const bar=$('#pb-bulk'),f=document.createElement('form');f.style.display='flex';f.style.gap='.3rem';
    f.innerHTML='<input type="text" list="pb-taglist" placeholder="'+esc(title)+'" style="width:14rem" required><button class="btn xs primary">OK</button><button type="button" class="btn xs">Cancel</button>';
    bar.appendChild(f);const i=f.querySelector('input');i.focus();
    const done=v=>{f.remove();res(v)};
    f.addEventListener('submit',e=>{e.preventDefault();done(i.value.trim())});
    f.querySelector('button[type=button]').addEventListener('click',()=>done(''));
    i.addEventListener('keydown',e=>{if(e.key==='Escape'){e.stopPropagation();e.preventDefault();done('')}});
  });
}
// keyboard: / search, arrows, Enter insert, Shift+Enter append, N new, E edit, S star
$('#pbdlg').addEventListener('keydown',e=>{
  if(!$('#pb-edit').classList.contains('hide')){if(e.key==='Escape'){e.preventDefault();pbShowList();pbRender()}return}
  const inQ=e.target.id==='pb-q',typing=/^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)&&!inQ;
  if(typing)return;
  const n=(PB.items||[]).length;
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();PB.cur=Math.max(0,Math.min(n-1,PB.cur+(e.key==='ArrowDown'?1:-1)));pbRender();const r=$('#pb-list .pb-row.sel');r&&r.scrollIntoView({block:'nearest'});return}
  if(e.key==='Enter'&&PB.cur>=0&&n){e.preventDefault();const r=$('#pb-list .pb-row[data-pbi="'+PB.cur+'"]');r&&r.dispatchEvent(new MouseEvent('click',{bubbles:true,shiftKey:e.shiftKey}));return}
  if(inQ)return;
  if(e.key==='/'){e.preventDefault();$('#pb-q').focus();return}
  const r=PB.items&&PB.items[PB.cur];
  if(e.key==='n'){e.preventDefault();pbEditOpen(null)}
  else if(e.key==='e'&&r&&r.kind!=='recent'){e.preventDefault();pbEditOpen(r)}
  else if(e.key==='s'&&r&&r.kind!=='recent'){e.preventDefault();const b=$('#pb-list .pb-row[data-pbi="'+PB.cur+'"] [data-pba="star"]');b&&b.click()}
});
$('#pb-q').addEventListener('keydown',e=>{if(e.key==='ArrowDown'&&(PB.items||[]).length){e.preventDefault();PB.cur=0;pbRender();$('#pb-list').focus()}});
// hover preview (~250 ms) with full text, negative, notes and thumbnail
let pbTipT=null;
function pbTipShow(row,x,y){
  const e=pbEntryOf(row);if(!e)return;const tip=$('#pb-tip'),th=pbThumbUrl(e.thumb);
  tip.innerHTML=(th?(IG_VIDEO_RE.test(e.thumb.filename)?'<video src="'+esc(th)+'" muted autoplay loop playsinline></video>':'<img src="'+esc(th)+'" alt="">'):'')+'<b>'+esc(e.kind==='wildcard'?'__'+e.name+'__':e.name)+'</b>\n'+esc(e.body)
    +(e.negative?'<div class="neg">Negative: '+esc(e.negative)+'</div>':'')+(e.notes?'<div class="neg">'+esc(e.notes)+'</div>':'')
    +(e.workflow?'<div class="neg">Workflow: '+esc(e.workflow)+'</div>':'');
  tip.classList.remove('hide');
  const w=tip.offsetWidth,h=tip.offsetHeight;
  tip.style.left=Math.min(window.innerWidth-w-12,x+16)+'px';tip.style.top=Math.max(8,Math.min(window.innerHeight-h-12,y+12))+'px';
}
$('#pb-list').addEventListener('mouseover',e=>{const r=e.target.closest('.pb-row');clearTimeout(pbTipT);if(!r||e.target.closest('.pb-act'))return $('#pb-tip').classList.add('hide');
  const x=e.clientX,y=e.clientY;pbTipT=setTimeout(()=>pbTipShow(r,x,y),250)});
$('#pb-list').addEventListener('mouseleave',()=>{clearTimeout(pbTipT);$('#pb-tip').classList.add('hide')});
$('#pbdlg').addEventListener('close',()=>{clearTimeout(pbTipT);$('#pb-tip').classList.add('hide')});
// import / export
$('#pb-importf').addEventListener('change',async e=>{
  const f=e.target.files[0];e.target.value='';if(!f)return;
  let d;try{d=JSON.parse(await f.text())}catch(_){return toast('Not a JSON file','err')}
  const entries=Array.isArray(d)?d:(d.entries||d.prompts||d.items||[]);
  try{const r=await pbApi('/import','POST',{entries,recent:Array.isArray(d)?null:d.recent});toast('Imported: '+r.added+' added, '+r.merged+' merged'+(r.skipped?', '+r.skipped+' skipped':''),'ok',8000);await pbLoad();pbRender()}
  catch(err){toast('Import failed: '+err.message,'err')}
});
async function pbSaveCurrent(thumb,body,negative){
  const f=pbFields();
  body=body!=null?body:(f.pos&&f.pos.value)||'';negative=negative!=null?negative:(f.neg&&f.neg.value)||'';
  if(!body.trim())return toast('The prompt box is empty','warn');
  if(!$('#pbdlg').open){pbResetFilters();pbShowList();$('#pbdlg').showModal();if(!PB.loaded)await pbLoad()}
  PB.tab='prompt';pbRender();
  pbEditOpen(null,{kind:'prompt',name:body.split(/[,.\n]/)[0].trim().slice(0,60),body,negative,thumb:thumb||null,tags:[]});
  $('#pb-e-name').select();
}
async function pbStarter(){
  const W={lighting:'golden hour light\nsoft overcast light\nneon-lit night\nharsh midday sun\ncandlelight\nblue hour twilight\nrim lighting\nwindow light',
    camera:'35mm film photo\nshot on 85mm lens, shallow depth of field\nwide angle, 24mm\nmedium format film\ndisposable camera flash photo\ntelephoto, compressed background',
    mood:'quiet and contemplative\nplayful\ncinematic tension\nwarm and nostalgic\nmelancholic\nserene',
    palette:'muted earth tones\nteal and orange\npastel colors\nmonochrome\nvibrant saturated colors\nwarm amber tones',
    weather:'light rain\nafter the rain, wet streets\nmorning fog\nclear sky\nhumid haze\nfalling snow'};
  let n=0;for(const [name,body] of Object.entries(W)){if(PB.entries.some(e=>e.kind==='wildcard'&&e.name===name))continue;try{await pbApi('','POST',{kind:'wildcard',name,body,tags:['starter']});n++}catch(_){}}
  toast(n?'Added '+n+' starter wildcards: '+Object.keys(W).map(k=>'__'+k+'__').join(' '):'Starter wildcards already exist','ok',9000);await pbLoad();PB.tab='wildcard';pbRender();
}
$('#ig-pbopen').addEventListener('click',()=>pbOpen());
// --- prompt-box tools: open bank (Ctrl/Cmd+K), save, slash quick insert, token hint
function pbFieldTools(id){
  return '<div class="pb-ftools"><button type="button" class="btn xs" data-pbo="'+id+'" title="Open the prompt bank for this box (Ctrl/Cmd+K)">📚 Bank</button>'
    +'<button type="button" class="btn xs" data-pbs="'+id+'" title="Save this prompt to the bank">★ Save</button>'
    +'<span class="hint">Type <kbd>/</kbd> to insert a saved prompt</span><span class="pb-wc" data-pbwc="'+id+'"></span></div>';
}
$('#ig-form').addEventListener('click',e=>{
  const o=e.target.closest('[data-pbo]'),s=e.target.closest('[data-pbs]');
  if(o){PB.target=o.dataset.pbo;pbOpen(o.dataset.pbo)}
  if(s){PB.target=s.dataset.pbs;pbSaveCurrent(null,$('#'+s.dataset.pbs).value)}
});
function pbWcHint(t){
  const h=$('[data-pbwc="'+t.id+'"]');if(!h)return;
  if(!pbHasTokens(t.value)){h.textContent='';return}
  const x=pbExpand(t.value);h.textContent=x.missing.length?'unknown wildcard: '+x.missing.map(n=>'__'+n+'__').join(', '):'✦ random per run';
  h.style.color=x.missing.length?'var(--err)':'';
}
function pbPopClose(){PB.pop=null;$('#pb-pop').classList.add('hide')}
function pbPopRender(){
  const P=PB.pop,box=$('#pb-pop');if(!P)return;
  box.innerHTML=P.items.length?P.items.map((e,i)=>'<div role="option" data-pbpi="'+i+'" class="'+(i===P.i?'sel':'')+'"><b>'+esc(e.kind==='wildcard'?'__'+e.name+'__':e.name)+'</b><span>'+esc(e.kind==='wildcard'?e.body.split('\n').filter(Boolean).slice(0,4).join(' · '):e.body)+'</span><span class="pb-kind">'+(e.kind==='wildcard'?'wildcard':(e.tags||[]).slice(0,2).map(t=>'#'+t).join(' '))+'</span></div>').join('')
    +'<div data-pbpi="-1"><b>Open prompt bank…</b><span>Ctrl/Cmd+K</span></div>':'<div data-pbpi="-1"><b>No match</b><span>Open prompt bank…</span></div>';
  const r=P.el.getBoundingClientRect();box.classList.remove('hide');
  box.style.left=Math.min(window.innerWidth-box.offsetWidth-8,r.left)+'px';
  box.style.top=(r.bottom+box.offsetHeight+8>window.innerHeight?Math.max(8,r.top-box.offsetHeight-4):r.bottom+4)+'px';
}
function pbPopPick(i){
  const P=PB.pop;if(!P)return;pbPopClose();
  const el=P.el;
  if(i<0){el.value=el.value.slice(0,P.start)+el.value.slice(el.selectionStart);PB.target=el.id;return pbOpen(el.id)}
  const e=P.items[i];if(!e)return;
  const before=el.value.slice(0,P.start),after=el.value.slice(el.selectionStart);
  const ins=e.kind==='wildcard'?'__'+e.name+'__':e.body;
  el.value=before+ins+after;el.selectionStart=el.selectionEnd=(before+ins).length;
  const f=pbFields();if(e.kind==='prompt'&&e.negative&&f.neg&&el!==f.neg&&!f.neg.value.trim())f.neg.value=e.negative;
  if(e.id&&e.kind==='prompt'){PB.used=e.id;pbApi('/'+e.id+'/use','POST',{workflow:$('#ig-wf').value||''}).catch(()=>{})}
  pbWcHint(el);igValues();
}
$('#ig-form').addEventListener('input',async e=>{
  const t=e.target;if(t.tagName!=='TEXTAREA'||!t.dataset.igkey)return;
  pbWcHint(t);
  const pos=t.selectionStart,before=t.value.slice(0,pos);
  // "/query" at the start or after whitespace/comma, or "__query" for wildcards
  const m=before.match(/(?:^|[\s,(])(\/|__)([\w .-]{0,40})$/);
  if(!m){pbPopClose();return}
  if(!PB.loaded)await pbLoad();
  const q=m[2].toLowerCase().trim(),wild=m[1]==='__';
  const items=PB.entries.filter(x=>(wild?x.kind==='wildcard':true)&&(!q||x.name.toLowerCase().includes(q)||(x.tags||[]).some(g=>g.includes(q))))
    .sort((a,b)=>(+b.name.toLowerCase().startsWith(q))-(+a.name.toLowerCase().startsWith(q))||(b.starred-a.starred)||((b.uses||0)-(a.uses||0))).slice(0,8);
  if(wild&&!items.length){pbPopClose();return}
  PB.pop={el:t,start:pos-m[1].length-m[2].length,items,i:0};pbPopRender();
});
$('#ig-form').addEventListener('keydown',e=>{
  const t=e.target;
  if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'&&t.tagName==='TEXTAREA'&&t.dataset.igkey){e.preventDefault();PB.target=t.id;pbOpen(t.id);return}
  const P=PB.pop;if(!P||P.el!==t)return;
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){e.preventDefault();P.i=(P.i+(e.key==='ArrowDown'?1:-1)+P.items.length+1)%(P.items.length+1);if(P.i===P.items.length)P.i=-1;pbPopRender();return}
  if(e.key==='Enter'||e.key==='Tab'){e.preventDefault();pbPopPick(P.i);return}
  if(e.key==='Escape'){e.preventDefault();e.stopPropagation();pbPopClose()}
},true);
$('#pb-pop').addEventListener('mousedown',e=>{const d=e.target.closest('[data-pbpi]');if(!d)return;e.preventDefault();pbPopPick(+d.dataset.pbpi)});
document.addEventListener('scroll',()=>PB.pop&&pbPopClose(),true);
$('#ig-form').addEventListener('focusout',e=>{if(PB.pop&&e.target===PB.pop.el)setTimeout(pbPopClose,120)});
// --- recall a render's prompt / save it with the image as thumbnail
async function pbRecall(s,save){
  try{
    const r=await api('/api/images/'+encodeURIComponent(s.dataset.host)+'/jobs/'+encodeURIComponent(s.dataset.pid)+'/prompt');
    if(!r.positive)return toast('No prompt text found in that run','warn');
    if(save)return pbSaveCurrent({host:s.dataset.host,filename:s.dataset.fn,subfolder:s.dataset.sub,type:s.dataset.type},r.positive,r.negative);
    pbApply({body:r.positive,negative:r.negative},'replace');toast('Prompt restored from that render','ok');
  }catch(err){toast('Could not read that run\'s prompt: '+err.message,'err')}
}
// recent log: record what was generated (the template, before wildcard expansion)
function pbRecord(body,negative){
  if(!body||!body.trim())return;
  pbApi('/recent','POST',{body,negative:negative||'',workflow:$('#ig-wf').value||'',host:IG.host||''})
    .then(()=>{PB.recent=[{body,negative,workflow:$('#ig-wf').value,ts:Date.now()}].concat(PB.recent.filter(r=>r.body!==body||(r.negative||'')!==(negative||''))).slice(0,100)}).catch(()=>{});
}

// ---------------------------------------------------------------- VRAM stack (top bar)
// Who holds each GPU's memory, and one-click release of what the panel manages.
const VS={data:null,busy:false};
const vsGB=mb=>(mb/1024).toFixed(mb>=10240?0:1)+' GB';
const VS_KIND={engine:'var(--primary)',comfy:'var(--tertiary, #b87ad9)',other:'var(--outline)',unattributed:'var(--outline-variant)'};
function vsSegColor(s,i){return s.kind==='engine'||s.kind==='comfy'?VS_KIND[s.kind]:(i%2?'var(--outline)':'color-mix(in oklab, var(--outline) 70%, var(--surface))')}
function vsBar(g,cls){
  const t=g.total_mb||1;
  return '<div class="'+cls+'" role="img" aria-label="'+esc(g.name+': '+vsGB(g.used_mb)+' of '+vsGB(g.total_mb)+' used')+'">'
    +g.segments.map((s,i)=>'<span style="width:'+(100*s.used_mb/t).toFixed(2)+'%;background:'+vsSegColor(s,i)+'" title="'+esc(s.label+': '+vsGB(s.used_mb))+'"></span>').join('')+'</div>';
}
function vsMain(d){return (d&&d.gpus||[])[0]||null}
function vsDrawPill(){
  const g=vsMain(VS.data),p=$('#hdrvram');
  if(!g){p.classList.add('hide');return}
  p.classList.remove('hide');
  const pct=g.used_mb/g.total_mb;
  p.classList.toggle('warn',pct>=0.9);
  $('#hdrvrambar').innerHTML=vsBar(g,'vram-mini-bar');
  $('#hdrvramtxt').innerHTML=(g.used_mb/1024).toFixed(1)+'<span class="vram-tot"> / '+Math.round(g.total_mb/1024)+'</span> GB';
  p.title=g.name+': '+vsGB(g.used_mb)+' used, '+vsGB(g.free_mb)+' free'+(g.reclaimable_mb?', '+vsGB(g.reclaimable_mb)+' the panel can release':'')+' (V)';
}
function vsDrawPop(){
  const b=$('#vrampop-body'),d=VS.data;
  if(!d||!d.gpus.length){b.innerHTML='<p class="hint">No GPU memory readings on this machine.</p>';return}
  b.innerHTML=d.gpus.map(g=>'<section class="vram-gpu" data-gpu="'+esc(g.id)+'"><div class="vram-hd"><b>'+esc(g.name)+'</b><span class="hint">'+vsGB(g.used_mb)+' of '+vsGB(g.total_mb)+' · '+vsGB(g.free_mb)+' free</span></div>'
    +vsBar(g,'vram-bar')
    +'<ul class="vram-list">'+g.segments.map((s,i)=>'<li><span class="vram-sw" style="background:'+vsSegColor(s,i)+'"></span>'
      +'<span class="vram-lab"'+(s.kind==='other'&&s.detail?' title="'+esc(s.detail+' · pid '+s.pids.join(', '))+'"':'')+'><b>'+esc(s.label)+'</b>'+(s.detail&&s.kind!=='other'?' <span class="hint">'+esc(s.detail)+'</span>':'')
      +(s.cached_mb?'<br><span class="hint">'+vsGB(s.cached_mb)+' of it is memory ROCm keeps until the process exits</span>':'')+'</span>'
      +'<span class="vram-gb">'+vsGB(s.used_mb)+'</span>'
      +(s.evict?'<button type="button" class="btn xs" data-vsevict="'+esc(s.evict)+'" data-vslabel="'+esc(s.label)+'" data-vskind="'+esc(s.kind)+'" title="Stop it and release its memory">Release</button>':'<span class="vram-na" title="Not managed by the panel">—</span>')
      +'</li>').join('')
    +'<li class="vram-free"><span class="vram-sw"></span><span class="vram-lab">Free</span><span class="vram-gb">'+vsGB(g.free_mb)+'</span><span></span></li></ul>'
    +(new Set(g.segments.filter(s=>s.evict).map(s=>s.evict)).size>1?'<div class="vram-ft"><button type="button" class="btn sm" data-vsreclaim="'+esc(g.id)+'">Release all the panel manages ('+vsGB(g.reclaimable_mb)+')</button></div>':'')
    +'</section>').join('');
}
async function vsLoad(refresh){
  try{VS.data=await api('/api/vram'+(refresh?'?refresh=1':''))}catch(_){return}
  vsDrawPill();if($('#vrampop').matches(':popover-open'))vsDrawPop();
  fitLiveRefresh();
}
function vsPlace(){
  const r=$('#hdrvram').getBoundingClientRect(),p=$('#vrampop');
  p.style.top=Math.round(r.bottom+6)+'px';
  p.style.left=Math.round(Math.max(8,Math.min(window.innerWidth-p.offsetWidth-8,r.left)))+'px';
}
function vsToggle(){
  const p=$('#vrampop');
  if(p.matches(':popover-open')){p.hidePopover();return}
  vsDrawPop();p.showPopover();vsPlace();vsLoad(true);
}
$('#hdrvram').addEventListener('click',vsToggle);
$('#vrampop').addEventListener('toggle',e=>$('#hdrvram').setAttribute('aria-expanded',String(e.newState==='open')));
function vsWhat(kind,label){
  return kind==='comfy'?'Restart <b>ComfyUI</b> to release its memory? Queued renders are kept: if any are queued it restarts once they finish. The next render reloads its model.'
    :'Stop <b>'+esc(label)+'</b>? Anything using it (chat, the proxy, coding agents) loses it until you start it again.';
}
$('#vrampop').addEventListener('click',async e=>{
  const ev=e.target.closest('[data-vsevict]'),rc=e.target.closest('[data-vsreclaim]');
  if(!ev&&!rc||VS.busy)return;
  const p=$('#vrampop');
  if(ev){
    p.hidePopover();
    if(!await confirmDlg('Release GPU memory',vsWhat(ev.dataset.vskind,ev.dataset.vslabel),ev.dataset.vskind==='comfy'?'Restart ComfyUI':'Stop',ev.dataset.vskind!=='comfy'))return;
    VS.busy=true;toast('Releasing '+ev.dataset.vslabel+'…','info');
    try{const x=await post('/api/vram/evict',{target:ev.dataset.vsevict});
      toast(x.scheduled?x.note:ev.dataset.vslabel+' stopped'+(x.freed_mb?': '+vsGB(x.freed_mb)+' released':''),'ok',8000)}
    catch(err){toast('Could not release '+ev.dataset.vslabel+': '+err.message,'err',10000)}
  }else{
    const g=(VS.data.gpus||[]).find(x=>x.id===rc.dataset.vsreclaim);if(!g)return;
    const names=[...new Set(g.segments.filter(s=>s.evict).map(s=>s.label))];
    p.hidePopover();
    if(!await confirmDlg('Release all managed GPU memory','Stop or restart <b>'+names.map(esc).join(', ')+'</b> on '+esc(g.name)+'? Queued image renders are kept: ComfyUI waits for its queue to finish.','Release all',true))return;
    VS.busy=true;toast('Releasing '+names.join(', ')+'…','info');
    try{const x=await post('/api/vram/reclaim',{gpu:g.id});
      const later=x.results.filter(r=>r.scheduled),bad=x.results.filter(r=>r.error);
      toast((x.freed_mb?vsGB(x.freed_mb)+' released':'Released')+(later.length?'; '+later.map(r=>r.note).join('; '):'')+(bad.length?'; failed: '+bad.map(r=>r.target+' ('+r.error+')').join(', '):''),bad.length?'warn':'ok',10000)}
    catch(err){toast('Release failed: '+err.message,'err',10000)}
  }
  VS.busy=false;vsLoad(true);pollStatus&&pollStatus(true);
});
document.addEventListener('keydown',e=>{
  if(e.key!=='v'&&e.key!=='V'||e.metaKey||e.ctrlKey||e.altKey)return;
  const t=e.target;if(t&&(t.tagName==='INPUT'||t.tagName==='TEXTAREA'||t.tagName==='SELECT'||t.isContentEditable))return;
  if($$('dialog[open]').length||$('#hdrvram').classList.contains('hide'))return;
  e.preventDefault();vsToggle();
});
window.addEventListener('resize',()=>{if($('#vrampop').matches(':popover-open'))vsPlace()});
setInterval(()=>{if(!document.hidden)poll('vram',()=>vsLoad(false))},4000);
vsLoad(false);

// ---------------------------------------------------------------- Work modes (top bar)
// One click puts this machine's GPU services in a saved state; the backend runs the steps.
const WM={d:null,edit:null,sel:null,timer:null};
async function wmLoad(){
  try{WM.d=await api('/api/modes')}catch(_){return}
  wmDrawPill();if($('#modepop').matches(':popover-open'))wmDrawPop();
  const run=WM.d.job&&WM.d.job.running;
  if(run&&!WM.timer)WM.timer=setInterval(()=>poll('modes',wmLoad),1500);
  if(!run&&WM.timer){clearInterval(WM.timer);WM.timer=null;
    const j=WM.d.job;if(j&&WM.wasRunning){toast(j.ok?'Mode ready: '+j.name:'Switching to '+j.name+' failed: '+j.error,j.ok?'ok':'err',j.ok?6000:15000);vsLoad(true);pollStatus&&pollStatus(true)}}
  WM.wasRunning=run;
}
function wmName(id){const m=(WM.d.modes||[]).find(x=>x.id===id);return m?m.name:null}
function wmDrawPill(){
  const d=WM.d,p=$('#hdrmode');
  if(!d||!d.systemd){p.classList.add('hide');return}
  p.classList.remove('hide');
  const j=d.job,t=$('#hdrmodetxt');
  p.classList.toggle('busy',!!(j&&j.running));p.classList.toggle('err',!!(j&&!j.running&&j.ok===false&&j.can_restore));
  if(j&&j.running){const s=j.steps.find(x=>x.status==='running');t.textContent='→ '+j.name+(s?' · '+s.text+(s.note?' ('+s.note+')':''):'')}
  else t.textContent=wmName(d.current)||(d.modes.length?'Custom':'Modes');
  p.title=(j&&j.running?'Switching to '+j.name:'Work mode: '+(wmName(d.current)||'none matches what is running'))+' (M)';
}
const WM_ICON={done:'✓',running:'…',failed:'✕',skipped:'–',cancelled:'–',pending:'·'};
function wmJobHtml(j){
  return '<div class="md-job"><b>'+(j.running?'Switching to ':j.ok?'Switched to ':'Could not switch to ')+esc(j.name)+'</b>'
    +'<ol class="md-steps">'+(j.steps.length?j.steps.map(s=>'<li class="st-'+s.status+'"><span aria-hidden="true">'+WM_ICON[s.status]+'</span> '+esc(s.text)+(s.note?' <span class="hint">'+esc(s.note)+'</span>':'')+(s.secs!=null&&s.secs>=1?' <span class="hint">'+Math.round(s.secs)+'s</span>':'')+'</li>').join(''):'<li class="hint">Nothing to change.</li>')+'</ol>'
    +(!j.running&&j.error?'<p class="md-err">'+esc(j.error)+'</p>':'')
    +'<div class="md-jobft">'+(j.running?'<button type="button" class="btn xs" data-wmcancel>Stop after this step</button>':'')
    +(j.can_restore?'<button type="button" class="btn xs primary" data-wmrestore>Restore previous state</button>':'')+'</div></div>';
}
function wmDrawPop(){
  const d=WM.d,b=$('#modepop-body');if(!d)return;
  const j=d.job,run=j&&j.running;
  b.innerHTML=(j&&(run||(Date.now()/1000-(j.finished||0)<600))?wmJobHtml(j):'')
    +(d.modes.length?'<ul class="md-modes">'+d.modes.map(m=>'<li'+(m.id===d.current?' class="cur"':'')+'><span class="md-mname"><b>'+esc(m.name)+'</b>'+(m.id===d.current?' <span class="tag ok">active</span>':'')+'<br><span class="hint">'+esc(wmSummary(m))+'</span></span>'
      +'<button type="button" class="btn xs'+(m.id===d.current?'':' primary')+'" data-wmapply="'+esc(m.id)+'"'+(run?' disabled':'')+'>'+(m.id===d.current?'Re-apply':'Switch')+'</button></li>').join('')+'</ul>'
      :'<p class="hint">No modes yet. A mode is a saved set of services to run or stop, like “Image generation: ComfyUI on, chat model off”.</p>')
    +'<div class="vram-ft"><button type="button" class="btn sm" data-wmedit>'+(d.modes.length?'Edit modes…':'Create a mode…')+'</button></div>';
}
const wmGpuShort=n=>(n||'').replace(/^(AMD )?Radeon (RX )?/,'').replace(/ \(integrated\)/,' (iGPU)');
function wmSvcLabel(sid){const s=(WM.d.services||[]).find(x=>x.id===sid);return s?s.label:sid.split(':')[1].replace(/\.service$/,'')}
function wmSummary(m){
  const on=[],off=[];
  for(const[sid,w]of Object.entries(m.services)){const g=w.gpu!=null?(WM.d.gpus.find(x=>x.index===w.gpu)||{}).name:null;(w.state==='on'?on:off).push(wmSvcLabel(sid)+(g?' on '+wmGpuShort(g):''))}
  return (on.length?'Runs '+on.join(', '):'')+(on.length&&off.length?' · ':'')+(off.length?'Stops '+off.join(', '):'')||'Changes nothing';
}
function wmPlace(){const r=$('#hdrmode').getBoundingClientRect(),p=$('#modepop');p.style.top=Math.round(r.bottom+6)+'px';p.style.left=Math.round(Math.max(8,Math.min(window.innerWidth-p.offsetWidth-8,r.left)))+'px'}
function wmToggle(){const p=$('#modepop');if(p.matches(':popover-open')){p.hidePopover();return}wmDrawPop();p.showPopover();wmPlace();wmLoad()}
$('#hdrmode').addEventListener('click',wmToggle);
$('#modepop').addEventListener('toggle',e=>$('#hdrmode').setAttribute('aria-expanded',String(e.newState==='open')));
async function wmApply(id){
  let pl;try{pl=await api('/api/modes/'+encodeURIComponent(id)+'/plan')}catch(e){return toast('Could not plan the switch: '+e.message,'err')}
  if(pl.thermal)return toast('Thermal lockout: '+pl.thermal+'. Wait for the GPU to cool.','err',10000);
  if(!pl.steps.length){toast(pl.mode.name+' is already active','info');return}
  const stops=pl.steps.filter(s=>s.op==='stop').length;
  if(!await confirmDlg('Switch to '+pl.mode.name,'<ol class="md-steps">'+pl.steps.map(s=>'<li>'+esc(s.text)+'</li>').join('')+'</ol>'
    +(pl.comfy_busy?'<p><b>ComfyUI has '+pl.comfy_busy+' job'+(pl.comfy_busy>1?'s':'')+' queued.</b> The switch waits for them to finish; none are dropped.</p>':'')
    +(stops?'<p class="hint">Anything using a stopped server (chat, the proxy, coding agents) loses it until you switch back.</p>':''),'Switch',false))return;
  try{await post('/api/modes/'+encodeURIComponent(id)+'/apply',{});WM.wasRunning=true;wmLoad()}catch(e){toast('Could not switch: '+e.message,'err',10000)}
}
$('#modepop').addEventListener('click',async e=>{
  const a=e.target.closest('[data-wmapply]');
  if(a){$('#modepop').hidePopover();return wmApply(a.dataset.wmapply)}
  if(e.target.closest('[data-wmedit]')){$('#modepop').hidePopover();return wmEdit()}
  if(e.target.closest('[data-wmcancel]')){try{await post('/api/modes/cancel',{});toast('Stopping after the current step','info')}catch(err){toast(err.message,'err')}return wmLoad()}
  if(e.target.closest('[data-wmrestore]')){
    if(!await confirmDlg('Restore previous state','Put the services the failed switch touched back the way they were?','Restore'))return;
    try{await post('/api/modes/restore',{});WM.wasRunning=true;wmLoad()}catch(err){toast('Could not restore: '+err.message,'err')}
  }
});
// ---- editor
function wmEdit(){
  WM.edit=JSON.parse(JSON.stringify(WM.d.modes));WM.sel=(WM.edit.find(m=>m.id===WM.d.current)||WM.edit[0]||{}).id||null;
  if(!WM.edit.length)wmNew();else wmDrawEd();
  $('#modedlg').showModal();
}
function wmNew(){
  const id='n'+Date.now().toString(36).slice(-6);
  WM.edit.push({id,name:'New mode',services:{}});WM.sel=id;wmDrawEd();
  setTimeout(()=>{const i=$('#md-name');if(i){i.focus();i.select()}},50);
}
function wmSel(){return WM.edit.find(m=>m.id===WM.sel)}
const WM_KIND={comfy:'ComfyUI',llama:'llama.cpp',avalon:'Avalon',strata:'Strata',panel:'Panel'};
function wmOpts(s,w){
  const v=!w?'':w.state==='off'?'off':w.gpu!=null?'gpu:'+w.gpu:'on';
  const o=[['','Leave as is']];
  if(s.kind==='panel')o.push(['off','Stop']);
  else{o.push(['on',s.kind==='comfy'?'Run (current GPU)':'Run']);if(s.kind==='comfy')for(const g of WM.d.gpus)o.push(['gpu:'+g.index,'Run on '+wmGpuShort(g.name)]);o.push(['off','Stop'])}
  return o.map(([k,l])=>'<option value="'+k+'"'+(k===v?' selected':'')+'>'+esc(l)+'</option>').join('');
}
function wmRow(s,m){
  const w=m.services[s.id];
  return '<div class="md-row'+(w?' set':'')+'"><span class="md-dot '+(s.active?'on':'')+'" title="'+(s.active?'Running now':'Stopped')+'"></span>'
    +'<span class="md-lab"><b>'+esc(s.label)+'</b> <span class="tag mut">'+esc(WM_KIND[s.kind]||s.kind)+(s.port?' :'+s.port:'')+'</span>'+(s.description?'<br><span class="hint">'+esc(s.description)+'</span>':'')+'</span>'
    +'<select data-mdsvc="'+esc(s.id)+'" aria-label="'+esc(s.label)+' in this mode">'+wmOpts(s,w)+'</select></div>';
}
function wmDrawEd(){
  $('#md-list').innerHTML=WM.edit.map(m=>'<button type="button" class="md-li'+(m.id===WM.sel?' sel':'')+'" data-mdsel="'+esc(m.id)+'">'+esc(m.name)+'</button>').join('')||'<p class="hint">No modes.</p>';
  const m=wmSel(),f=$('#md-form');$('#md-del').disabled=!m;
  if(!m){f.innerHTML='<p class="hint">Create a mode to start.</p>';return}
  // what this mode touches first, then what is running, then the rest
  const rank=s=>(m.services[s.id]?0:2)+(s.active?0:1);
  const sv=WM.d.services.slice().sort((a,b)=>rank(a)-rank(b)||a.label.localeCompare(b.label)),gpu=sv.filter(s=>!s.cpu&&s.kind!=='panel'),cpu=sv.filter(s=>s.cpu),pan=sv.filter(s=>s.kind==='panel');
  const known=new Set(sv.map(s=>s.id)),gone=Object.keys(m.services).filter(k=>!known.has(k));
  f.innerHTML='<label class="field"><span>Name</span><input type="text" id="md-name" maxlength="40" value="'+esc(m.name)+'"></label>'
    +'<p class="hint">Pick what runs and what stops in this mode. “Leave as is” services are not touched. Stops run first, then starts; each start waits until the server answers.</p>'
    +'<h3 class="md-h">GPU services</h3>'+gpu.map(s=>wmRow(s,m)).join('')
    +'<h3 class="md-h">Started from the panel</h3>'+pan.map(s=>wmRow(s,m)).join('')
    +(cpu.length?'<details class="md-cpu"'+(cpu.some(s=>m.services[s.id])?' open':'')+'><summary>CPU-only services ('+cpu.length+')</summary>'+cpu.map(s=>wmRow(s,m)).join('')+'</details>':'')
    +(gone.length?'<p class="md-err">This mode lists '+gone.map(g=>esc(g.split(':')[1])).join(', ')+', which no longer exist'+(gone.length>1?'':'s')+' here. Saving drops '+(gone.length>1?'them':'it')+'.</p>':'');
}
$('#md-list').addEventListener('click',e=>{const b=e.target.closest('[data-mdsel]');if(b){WM.sel=b.dataset.mdsel;wmDrawEd()}});
$('#md-form').addEventListener('input',e=>{if(e.target.id==='md-name'){wmSel().name=e.target.value;const b=$('#md-list [data-mdsel="'+WM.sel+'"]');if(b)b.textContent=e.target.value||'(unnamed)'}});
$('#md-form').addEventListener('change',e=>{
  const sel=e.target.closest('[data-mdsvc]');if(!sel)return;
  const m=wmSel(),v=sel.value,id=sel.dataset.mdsvc;
  if(!v)delete m.services[id];else if(v==='on'||v==='off')m.services[id]={state:v};else m.services[id]={state:'on',gpu:parseInt(v.slice(4),10)};
  sel.closest('.md-row').classList.toggle('set',!!v);
});
$('#md-new').addEventListener('click',wmNew);
$('#md-cancel').addEventListener('click',()=>$('#modedlg').close());
$('#md-del').addEventListener('click',async()=>{
  const m=wmSel();if(!m)return;
  if(!await confirmDlg('Delete mode','Delete <b>'+esc(m.name)+'</b>? Nothing running is changed.','Delete',true))return;
  WM.edit=WM.edit.filter(x=>x!==m);WM.sel=(WM.edit[0]||{}).id||null;wmDrawEd();
});
$('#md-save').addEventListener('click',async()=>{
  const known=new Set(WM.d.services.map(s=>s.id));
  const modes=WM.edit.map(m=>({id:/^n[a-z0-9]+$/.test(m.id)&&m.id.length>8?null:m.id,name:(m.name||'').trim(),services:Object.fromEntries(Object.entries(m.services).filter(([k])=>known.has(k)))}));
  const empty=modes.find(m=>!Object.keys(m.services).length);
  if(empty)return toast('“'+(empty.name||'(unnamed)')+'” changes nothing: set at least one service to Run or Stop','warn',8000);
  try{const r=await api('/api/modes',{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({modes})});toast('Saved '+r.modes.length+' mode'+(r.modes.length===1?'':'s'),'ok');$('#modedlg').close();wmLoad()}
  catch(e){toast('Could not save: '+e.message,'err',10000)}
});
document.addEventListener('keydown',e=>{
  if(e.key!=='m'&&e.key!=='M'||e.metaKey||e.ctrlKey||e.altKey)return;
  const t=e.target;if(t&&(t.tagName==='INPUT'||t.tagName==='TEXTAREA'||t.tagName==='SELECT'||t.isContentEditable))return;
  if($$('dialog[open]').length||$('#hdrmode').classList.contains('hide'))return;
  e.preventDefault();wmToggle();
});
setInterval(()=>{if(!document.hidden&&!WM.timer)poll('modes',wmLoad)},10000);
wmLoad();

// ---------------------------------------------------------------- Engines overview
// One table for every engine on this machine: panel engines, inference systemd units, remote hosts.
const EN_TONE={ok:'ok',warn:'warn',err:'err',off:''};
function enDot(){
  const ds=['#nd-server','#nd-strata','#nd-avalon','#nd-keyhole','#nd-maya','#nd-remote'].map(id=>($(id)||{}).className||'');
  const st=ds.some(c=>/\bwarn\b/.test(c))?'warn':ds.some(c=>/\bok\b/.test(c))?'ok':'';
  const d=$('#nd-engines');if(d)d.className='ndot'+(st?' '+st:'');
}
function enRows(){
  const rows=[],units=(WM.d&&WM.d.services||[]).filter(s=>s.kind!=='panel');
  const ap=(AV&&AV.port)||8086;
  const llamaOn=ACTIVE&&ACTIVE.port!==ap;
  rows.push({name:'llama.cpp',kind:'panel',tab:'server',on:!!llamaOn,tone:llamaOn?(ACTIVE.ready?'ok':'warn'):'off',
    state:llamaOn?(ACTIVE.ready?'ready':'loading'):'stopped',model:llamaOn?(ACTIVE.alias||String(ACTIVE.model||'').split('/').pop()):'',
    ep:llamaOn?':'+ACTIVE.port:'',note:llamaOn&&ACTIVE.unit?'systemd '+ACTIVE.unit.replace(/\.service$/,''):'',stop:'/api/server/stop'});
  const avOn=AV&&AV.running;
  rows.push({name:'Avalon',kind:'panel',tab:'avalon',on:!!avOn,tone:avOn?(AV.state==='ready'?'ok':'warn'):'off',state:avOn?(AV.state||'running'):'stopped',
    model:avOn?String(AV.model||'').split('/').pop():'',ep:avOn&&AV.port?':'+AV.port:'',stop:'/api/avalon/stop'});
  const khOn=KH&&KH.running;
  if(khOn||KH&&KH.installed)rows.push({name:'Keyhole',kind:'panel',tab:'keyhole',on:!!khOn,tone:khOn?(KH.state==='ready'?'ok':'warn'):'off',state:khOn?KH.state:'stopped',
    model:khOn?KH.model:'',ep:khOn?':'+KH.port:'',stop:'/api/keyhole/stop'});
  const stOn=STRATA&&STRATA.running;
  if(STRATA&&STRATA.installed!==false||stOn)rows.push({name:'Strata',kind:'panel',tab:'strata',on:!!stOn,tone:stOn?(STRATA.health==='ready'?'ok':'warn'):'off',
    state:stOn?(STRATA.health||'running'):'stopped',model:stOn?(STRATA.alias||STRATA.model||''):'',ep:stOn&&STRATA.port?':'+STRATA.port:'',stop:'/api/strata/stop'});
  const myOn=MAYA&&MAYA.running;
  if(myOn||MAYA&&MAYA.installed!==false)rows.push({name:'Maya',kind:'panel',tab:'maya',on:!!myOn,tone:myOn?(MAYA.state==='ready'?'ok':'warn'):'off',
    state:myOn?(MAYA.state||'running'):'stopped',model:myOn?(MAYA.model_name||''):'',ep:myOn&&MAYA.port?':'+MAYA.port:'',stop:'/api/maya/stop'});
  for(const u of units){
    const adopted=ACTIVE&&ACTIVE.unit===u.unit;
    rows.push({name:u.label,kind:u.kind==='comfy'?'ComfyUI':u.kind==='strata'?'Strata':u.kind==='avalon'?'Avalon':'llama.cpp',unit:u.unit,cpu:u.cpu,
      tab:u.kind==='comfy'?'images':adopted?'server':null,on:!!u.active,tone:u.active?'ok':u.state==='failed'?'err':'off',state:u.state||'',
      model:u.description||'',ep:u.port?':'+u.port:'',note:(u.cpu?'CPU':'')+(u.kind==='comfy'&&u.gpu!=null&&WM.d.gpus.length?(u.cpu?' · ':'')+wmGpuShort((WM.d.gpus.find(g=>g.index===u.gpu)||{}).name||''):'')+(adopted?' · managed as llama.cpp':'')});
  }
  for(const h of (RM.hosts||[])){
    const s=h.status||{},st=s.state||'unknown';
    const local=/^https?:\/\/(127\.0\.0\.1|localhost)[:/]/.test(String(h.base_url||''));   // a local unit watched as a host
    rows.push({name:h.name,kind:'remote',tab:'remote',on:st==='up',tone:st==='up'?'ok':st==='down'?(local?'off':'err'):st==='disabled'?'off':'warn',state:st==='down'&&local?'stopped':st,
      model:s.model||'',ep:String(h.base_url||'').replace(/^https?:\/\//,''),note:s.live_tok_s!=null?s.live_tok_s+' t/s':''});
  }
  return rows;
}
function enDraw(fetch){
  if(fetch){if(!WM.d)wmLoad();if(Date.now()-RM_AT>15000)loadRemote()}
  const rows=enRows(),box=$('#en-tbl');if(!box)return;
  const up=rows.filter(r=>r.on).length;
  $('#en-sum').textContent=up+' running · '+rows.length+' engines';
  // running first, then the panel's engines and remote hosts; stopped services fold away
  rows.forEach((r,i)=>r.i=i);
  const main=rows.filter(r=>r.on||!r.unit).sort((a,b)=>(b.on-a.on)||(a.i-b.i)),rest=rows.filter(r=>!r.on&&r.unit);
  const open=box.querySelector('details.en-more[open]')!==null;
  const rowH=r=>enRowHtml(r,r.i);
  box.innerHTML='<div class="erow ehead" role="row"><span></span><span role="columnheader">Engine</span><span role="columnheader">Model</span><span role="columnheader">Endpoint</span><span role="columnheader">State</span><span></span></div>'
    +main.map(rowH).join('')
    +(rest.length?'<details class="en-more"'+(open?' open':'')+'><summary>'+rest.length+' stopped service'+(rest.length>1?'s':'')+'</summary>'+rest.map(rowH).join('')+'</details>':'');
  box._rows=rows;
}
function enRowHtml(r,i){
  return '<div class="erow'+(r.on?' on':'')+'" role="row" data-eni="'+i+'"><span class="ndot'+(r.tone&&r.tone!=='off'?' '+r.tone:'')+'" aria-hidden="true"></span>'
      +'<span class="en-name" role="cell"><b>'+esc(r.name)+'</b> <span class="mt">'+esc(r.kind==='panel'?'panel':r.kind)+'</span>'+(r.note?'<br><span class="hint">'+esc(r.note)+'</span>':'')+'</span>'
      +'<span class="en-model'+(r.model?'':' nil')+'" role="cell" title="'+esc(r.model)+'">'+(r.model?esc(r.model):'<span class="hint">—</span>')+'</span>'
      +'<span class="num'+(r.ep?'':' nil')+'" role="cell">'+(r.ep?esc(r.ep):'<span class="hint">—</span>')+'</span>'
      +'<span role="cell"><span class="tag '+(EN_TONE[r.tone]||'')+'">'+esc(r.state||'—')+'</span></span>'
      +'<span class="acts" role="cell">'
      +(r.unit?(r.on?'<button class="btn xs" data-enact="stop">Stop</button>':'<button class="btn xs" data-enact="start">Start</button>')
        :(r.on&&r.stop?'<button class="btn xs" data-enact="stop">Stop</button>':''))
      +(r.tab?'<button class="btn xs ghost" data-enact="open">Open →</button>':'')+'</span></div>';
}
$('#en-tbl').addEventListener('click',async e=>{
  const b=e.target.closest('[data-enact]');if(!b)return;
  const r=$('#en-tbl')._rows[+b.closest('[data-eni]').dataset.eni];if(!r)return;
  const act=b.dataset.enact;
  if(act==='open')return setTab(r.tab);
  if(r.unit){
    const comfy=r.kind==='ComfyUI';
    if(act==='stop'&&!await confirmDlg('Stop '+r.name,comfy?'Stop <b>'+esc(r.name)+'</b>? If renders are queued it waits for them to finish.':'Stop <b>'+esc(r.name)+'</b>? Anything using it loses it until you start it again.','Stop',!comfy))return;
    b.disabled=true;
    try{const x=await post('/api/modes/unit',{unit:r.unit,action:act});toast(x.note||(r.name+(act==='stop'?' stopped':' starting…')),x.scheduled?'warn':'ok',x.scheduled?10000:4000)}
    catch(err){toast((act==='stop'?'Stop':'Start')+' failed: '+err.message,'err',10000)}
    await wmLoad();enDraw(false);vsLoad(true);return;
  }
  if(act==='stop'){
    if(!await confirmDlg('Stop '+r.name,'Stop <b>'+esc(r.name)+'</b>'+(r.model?' ('+esc(r.model)+')':'')+'? Anything using it loses it until you start it again.','Stop',true))return;
    b.disabled=true;USER_STOP_AT=Date.now();
    try{await post(r.stop,{});toast(r.name+' stopped','ok')}catch(err){toast('Stop failed: '+err.message,'err',10000)}
    pollStatus(true);vsLoad(true);
  }
});

// ---------------------------------------------------------------- thermal chip
const TH_TXT={normal:'OK',cool_hw:'cooling',downshift:'throttling',killswitch:'stopped'};
async function thLoad(){
  let t=null;try{t=await api('/api/agent/thermal')}catch(_){}
  const g=VIT&&VIT.gpu,p=$('#hdrtherm');
  const temp=g&&(g.temp!=null?g.temp:g.temp_edge);
  if(temp==null&&!(t&&t.config&&t.config.enabled)){p.classList.add('hide');return}
  p.classList.remove('hide');
  const st=t&&t.config&&t.config.enabled?(t.state||'normal'):null;
  p.className='pill therm-pill'+(st==='killswitch'||st==='downshift'?' err':st==='cool_hw'?' warn':temp!=null&&temp>=85?' warn':' ok');
  $('#hdrthermtxt').textContent=(temp!=null?Math.round(temp)+'°C':'GPU')+(st?' · '+(TH_TXT[st]||st):'');
  p.title='GPU '+(temp!=null?Math.round(temp)+'°C':'temperature unknown')+(g&&g.temp_mem!=null?' · memory '+Math.round(g.temp_mem)+'°C':'')
    +(st?' · thermal guard: '+(TH_TXT[st]||st):' · thermal guard off')+' (click for the guard settings)';
}
$('#hdrtherm').addEventListener('click',()=>openSection('agent','ag-thermal'));
setInterval(()=>{if(!document.hidden)poll('therm',async()=>{if(!VIT||Date.now()-VT>8000){try{VIT=await api('/api/vitals');VT=Date.now()}catch(_){}}await thLoad()})},10000);
setTimeout(()=>poll('therm',async()=>{if(!VIT){try{VIT=await api('/api/vitals');VT=Date.now()}catch(_){}}await thLoad()}),1500);

// ---------------------------------------------------------------- Proxy: copyable client setups
function rqAgentCards(s){
  const box=$('#rq-agents');if(!box)return;
  if(!s||!s.base_url){box.innerHTML='<p class="hint">Turn the proxy on to get stable URLs for your tools.</p>';return}
  const key=RQ_CFG&&RQ_CFG.require_key?'<your client key>':'local';
  const cards=[
    ['Claude Code','Anthropic API',`ANTHROPIC_BASE_URL=${s.anthropic_base_url} ANTHROPIC_AUTH_TOKEN=${key} claude`],
    ['Codex CLI','after Write agent configs',`codex --profile inference-console`],
    ['Aider','OpenAI API',`aider --openai-api-base ${s.base_url} --openai-api-key ${key} --model openai/<model>`],
    ['Any OpenAI client','Cursor, Open WebUI, scripts',`base_url: ${s.base_url}\napi_key:  ${key}`],
  ];
  box.innerHTML=cards.map(([t,sub,cmd],i)=>'<div class="agcard"><div class="agcard-hd"><b>'+esc(t)+'</b><span class="hint">'+esc(sub)+'</span>'
    +'<button class="btn xs ghost" data-rqcopy="'+i+'" title="Copy">Copy</button></div><pre class="num">'+esc(cmd)+'</pre></div>').join('');
  box._cmds=cards.map(c=>c[2]);
}
$('#rq-agents').addEventListener('click',e=>{const b=e.target.closest('[data-rqcopy]');if(b)copy($('#rq-agents')._cmds[+b.dataset.rqcopy],'Command')});
$('#rq-syncagents').addEventListener('click',()=>openAgentsDlg(null,false));

// ---------------------------------------------------------------- ops tokens for the `ic` CLI
async function tkLoad(){
  let d;try{d=await api('/api/tokens')}catch(e){$('#tk-list').innerHTML='<p class="hint">Could not load tokens: '+esc(e.message)+'</p>';return}
  const ago=t=>{if(!t)return 'never';const s=Math.max(1,Math.round(Date.now()/1000-t));return s>=172800?Math.round(s/86400)+' days ago':fmtUp(s)+' ago'};
  $('#tk-list').innerHTML=d.tokens.length?'<div class="etbl">'+d.tokens.map(t=>'<div class="erow tkrow"><span class="ndot'+(t.last_used&&Date.now()/1000-t.last_used<86400*7?' ok':'')+'"></span>'
    +'<span class="en-name"><b>'+esc(t.name)+'</b></span><span class="hint">made '+ago(t.created)+'</span><span class="hint">used '+ago(t.last_used)+'</span>'
    +'<span class="acts"><button class="btn xs danger" data-tkdel="'+esc(t.id)+'" data-tkname="'+esc(t.name)+'">Revoke</button></span></div>').join('')+'</div>'
    :'<p class="hint">No tokens yet.</p>';
}
$('#tk-name').addEventListener('keydown',e=>{if(e.key==='Enter')$('#tk-new').click()});
$('#tk-new').addEventListener('click',async()=>{
  const name=$('#tk-name').value.trim();
  if(!name){$('#tk-name').focus();return toast('Name the token after the machine or script that will use it','warn')}
  try{const r=await post('/api/tokens',{name});
    const url=location.origin;
    const box=$('#tk-show');box.classList.remove('hide');
    box.innerHTML='<b>'+esc(r.name)+'</b>: copy this now, it is not shown again.<br><code>ic setup '+esc(url)+' '+esc(r.token)+'</code> <button class="btn xs" id="tk-copy">Copy</button>';
    $('#tk-copy').onclick=()=>copy('ic setup '+url+' '+r.token,'Setup command');
    $('#tk-name').value='';tkLoad()}
  catch(e){toast('Could not make a token: '+e.message,'err')}
});
$('#tk-list').addEventListener('click',async e=>{
  const b=e.target.closest('[data-tkdel]');if(!b)return;
  if(!await confirmDlg('Revoke token','Revoke <b>'+esc(b.dataset.tkname)+'</b>? <code>ic</code> on that machine stops working until you give it a new token.','Revoke',true))return;
  try{await api('/api/tokens/'+encodeURIComponent(b.dataset.tkdel),{method:'DELETE'});toast('Revoked','ok');$('#tk-show').classList.add('hide');tkLoad()}
  catch(err){toast('Revoke failed: '+err.message,'err')}
});
