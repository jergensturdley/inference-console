const SUN='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5M17.5 17.5L19 19M19 5l-1.5 1.5M6.5 17.5L5 19"/></svg>';
const MOON='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M20 14a8 8 0 01-9.5-9.5A8 8 0 1020 14z"/></svg>';
function $(s){return document.querySelector(s)}
const sysMQ=matchMedia('(prefers-color-scheme: light)');
function sysScheme(){return sysMQ.matches?'light':'dark'}
function syncTheme(){
 const stored=(()=>{try{return localStorage.getItem('ic.theme')}catch(_){return null}})();
 const eff=(stored==='light'||stored==='dark')?stored:sysScheme();
 document.documentElement.dataset.theme=eff;
 const meta=$('meta[name="color-scheme"]');
 if(meta)meta.content=(stored==='light'||stored==='dark')?stored:'light dark';
 $('#theme').innerHTML=eff==='dark'?SUN:MOON;
 $('#theme').title=eff==='dark'?'Switch to light theme':'Switch to dark theme';
}
syncTheme();
sysMQ.addEventListener('change',syncTheme);
window.addEventListener('storage',e=>{if(e.key==='ic.theme')syncTheme()});
$('#theme').onclick=()=>{
 const cur=document.documentElement.dataset.theme||sysScheme();
 const next=cur==='dark'?'light':'dark';
 try{
  if(next===sysScheme())localStorage.removeItem('ic.theme');
  else localStorage.setItem('ic.theme',next);
 }catch(_){}
 syncTheme();
};
function safeNext(n){
 n=String(n||'');
 if(n.charAt(0)!=='/'||n.charAt(1)==='/'||n.charAt(1)==='\\'||/[\u0000-\u001f]/.test(n)||n.indexOf('/login')===0)return '/';
 return n;
}
async function go(ev){ev.preventDefault();
 const m=$('#msg'),b=$('#go'),pw=$('#pw');m.textContent='';
 b.disabled=true;b.textContent='Verifying…';
 try{const r=await fetch('/api/login',{method:'POST',headers:{'Content-Type':'application/json','X-IC':'1'},
  body:JSON.stringify({password:pw.value})});
  if(r.ok){location.replace(safeNext(new URLSearchParams(location.search).get('next')));return}
  m.textContent=(r.status===429)?'Too many attempts — wait 5 minutes.':'Incorrect password.';
  pw.select();
 }catch(e){m.textContent='Failed: '+e}
 b.disabled=false;b.textContent='Unlock console'}
document.querySelector('form').addEventListener('submit',go);
