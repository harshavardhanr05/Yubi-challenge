"""Single-page Valuation Studio (HTML + vanilla JS, no build step, no external requests)."""

from __future__ import annotations

CSS = """
:root{--bg:#fcfcfb;--card:#fff;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--accent:#2a6fdb}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1c1c1b;--ink:#f2f1ee;--ink2:#aaa9a4;--line:#34332f;--accent:#6aa3ff}}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--ink)}
header{display:flex;flex-wrap:wrap;align-items:center;gap:12px 24px;padding:12px 20px;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0}h1 small{color:var(--ink2);font-weight:400}
nav{display:flex;gap:4px}nav button{border:0;background:none;color:var(--ink2);font:inherit;padding:6px 12px;border-radius:6px;cursor:pointer}
nav button[aria-selected=true]{background:var(--accent);color:#fff}
main{max-width:1180px;margin:0 auto;padding:16px 20px 48px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:14px}
.row{display:flex;flex-wrap:wrap;gap:16px}.col{flex:1 1 320px;min-width:0}
label{display:block;font-size:12px;color:var(--ink2);margin:6px 0 2px}
input,select,button.go{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink);width:100%}
button.go{background:var(--accent);color:#fff;border:0;cursor:pointer;margin-top:10px;padding:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:8px}
.big{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.sub{font-size:12px;color:var(--ink2)}
.g{display:inline-block;min-width:1.8em;text-align:center;border-radius:5px;color:#fff;font-weight:700;padding:1px 8px}
.gA{background:#1a7f4b}.gB{background:#2a6fdb}.gC{background:#b7791f}.gD{background:#c0392b}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--ink2);font-weight:500}
svg{width:100%;height:auto;display:block}.leg{font-size:12px;color:var(--ink2)}
.err{color:#c0392b;margin:8px 0}.hide{display:none}ul{margin:4px 0;padding-left:18px}
.pill{display:inline-block;border:1px solid var(--line);border-radius:12px;padding:0 8px;font-size:12px;margin:2px 4px 2px 0}
a{color:var(--accent)}
"""

BODY = """
<header><h1>IlliquidIQ <small>Valuation Studio</small></h1>
<nav role="tablist"><button data-tab="value" aria-selected="true">Value a bond</button>
<button data-tab="new">Value a new bond</button><button data-tab="proof">Evidence</button></nav>
<span class="sub" id="status"></span></header>
<main>
<div class="err" id="err" role="alert"></div>
<section id="tab-value">
 <div class="card"><div class="row"><div class="col"><label for="q">Bond (ISIN)</label>
 <input id="q" list="isins" autocomplete="off" placeholder="type or pick an ISIN"><datalist id="isins"></datalist></div>
 <div class="col"><label for="dt">Valuation date: <b id="dlab"></b></label>
 <input id="dt" type="range" min="0" max="0" value="0"></div>
 <div class="col"><label for="mode">Chart</label><select id="mode"><option value="spread">Spread over G-sec (bp)</option>
 <option value="price">Clean price</option></select></div></div></div>
 <div class="row"><div class="col" style="flex:2 1 520px"><div class="card"><svg id="chart" viewBox="0 0 720 340"></svg>
 <div class="leg" id="leg"></div></div></div>
 <div class="col"><div class="card" id="card"></div>
 <div class="card"><b>What if the spread moves?</b><label for="shock">Spread shock: <b id="shl">0</b> bp</label>
 <input id="shock" type="range" min="-300" max="300" step="5" value="0"><div id="wi" class="sub"></div></div></div></div>
</section>
<section id="tab-new" class="hide"><div class="row"><div class="col"><div class="card">
 <b>Value a bond that has never traded</b><p class="sub">Pick an issuer, describe the term sheet, get a fair spread, yield and price with calibrated intervals.</p>
 <label for="n-iss">Issuer (rating, sector)</label><select id="n-iss"></select>
 <div class="grid"><div><label for="n-yrs">Tenor (years)</label><input id="n-yrs" type="number" value="5" min="0.1" max="40" step="0.1"></div>
 <div><label for="n-cpn">Coupon (% p.a.)</label><input id="n-cpn" type="number" value="9" min="0" max="30" step="0.05"></div>
 <div><label for="n-frq">Coupons per year</label><select id="n-frq"><option>1</option><option>2</option><option>4</option><option>12</option><option value="0">0 (zero coupon)</option></select></div>
 <div><label for="n-dc">Day count</label><select id="n-dc"></select></div>
 <div><label for="n-size">Issue size (Rs cr)</label><input id="n-size" type="number" value="150" min="1" step="10"></div>
 <div><label for="n-sen">Seniority</label><select id="n-sen"></select></div></div>
 <label for="n-dt">Valuation date: <b id="n-dlab"></b></label><input id="n-dt" type="range" min="0" max="0" value="0">
 <button class="go" id="n-go">Value this bond</button></div></div>
 <div class="col"><div class="card" id="n-card"><span class="sub">Result appears here.</span></div>
 <div class="card hide" id="n-peers"></div></div></div>
</section>
<section id="tab-proof" class="hide"><div class="card" id="proof"></div></section>
</main>
"""

JS = r"""
(function(){
var $=function(i){return document.getElementById(i)},M=null,H=null,idx=0,timer=null,cur='';
function el(t,a,x){var e=document.createElement(t);if(a)for(var k in a)e.setAttribute(k,a[k]);if(x!=null)e.textContent=x;return e}
function f(v,n){return v==null?'–':Number(v).toFixed(n==null?2:n)}
function api(u,o){return fetch(u,o).then(function(r){return r.json().then(function(j){if(!r.ok)throw new Error(j.error||r.status);return j})})}
function fail(e){$('err').textContent=e.message||String(e)}
function ok(){$('err').textContent=''}
function chip(g){return el('span',{'class':'g g'+g},g)}
function opt(s,v,t){var o=el('option',{value:v},t||v);s.appendChild(o)}
function card(box,r){box.replaceChildren();var top=el('div',{'class':'row'});
 var a=el('div');a.appendChild(chip(r.grade));a.appendChild(el('span',{'class':'sub'},'  '+M.grades[r.grade]));box.appendChild(a);
 var g=el('div',{'class':'grid'});
 [['Fair spread (bp)',f(r.spread_bps),'90%: '+f(r.spread_lo_90)+' to '+f(r.spread_hi_90)],
  ['Yield (%)',f(r.yield_pct,3),'curve '+f(r.curve_yield_pct,3)+'%'],
  ['Clean price',f(r.clean_price,3),'90%: '+f(r.clean_lo_90,3)+' to '+f(r.clean_hi_90,3)]].forEach(function(x){
  var d=el('div');d.appendChild(el('div',{'class':'sub'},x[0]));d.appendChild(el('div',{'class':'big'},x[1]));d.appendChild(el('div',{'class':'sub'},x[2]));g.appendChild(d)});
 box.appendChild(g);
 var t=el('table'),h=el('tr');['interval','spread (bp)','clean price'].forEach(function(c){h.appendChild(el('th',null,c))});t.appendChild(h);
 ['80','90','95'].forEach(function(l){var tr=el('tr');tr.appendChild(el('td',null,l+'%'));
  tr.appendChild(el('td',null,f(r['spread_lo_'+l])+' to '+f(r['spread_hi_'+l])));
  tr.appendChild(el('td',null,f(r['clean_lo_'+l],3)+' to '+f(r['clean_hi_'+l],3)));t.appendChild(tr)});
 box.appendChild(t);
 var s=el('div',{'class':'sub'},'Modified duration '+f(r.mod_duration,2)+' | DV01 '+f(r.dv01,4)+' | accrued '+f(r.accrued,3)+' | dirty '+f(r.dirty_price,3)+' | settles '+r.settle_date);
 s.style.marginTop='6px';box.appendChild(s);
 box.appendChild(el('div',{'class':'sub'},(r.days_since_last_trade<0?'Never traded before this date':'Last traded '+f(r.days_since_last_trade,0)+' days earlier')+' | '+f(r.n_comparables,0)+' comparable bonds'));
 box.appendChild(el('b',null,r.flags.length?'Why this is less certain':'No low-confidence flags'));
 if(r.flags.length){var ul=el('ul');r.flags.forEach(function(x){var li=el('li');li.appendChild(el('b',null,x));
  var why=M.flags.filter(function(y){return y[0]===x})[0];li.appendChild(document.createTextNode(': '+(why?why[1]:'')));ul.appendChild(li)});box.appendChild(ul)}}
function bx(i){var d=H.dates;return d.length<2?60:54+(Date.parse(d[i])-Date.parse(d[0]))/Math.max(1,Date.parse(d[d.length-1])-Date.parse(d[0]))*(720-54-12)}
function chart(){var svg=$('chart');svg.replaceChildren();if(!H||!H.dates.length)return;var sp=$('mode').value==='spread',n=H.dates.length,i;
 var P=sp?['spread_bps','spread_lo_95','spread_hi_95','spread_lo_90','spread_hi_90','spread_lo_80','spread_hi_80']:['clean_price',null,null,'clean_lo_90','clean_hi_90',null,null];
 var vals=H[P[0]].concat(H[P[3]],H[P[4]]);if(sp)vals=vals.concat(H.true_spread||[]);vals=vals.filter(function(v){return v!=null}).sort(function(a,b){return a-b});
 var lo=vals[Math.floor(vals.length*0.01)],hi=vals[Math.ceil(vals.length*0.99)-1];if(!(hi>lo)){lo-=1;hi+=1}var pd=(hi-lo)*0.06;lo-=pd;hi+=pd;
 function Y(v){v=Math.min(hi,Math.max(lo,v));return 340-28-(v-lo)/(hi-lo)*(340-28-12)}
 function S(t,a){var e=document.createElementNS('http://www.w3.org/2000/svg',t);for(var k in a)e.setAttribute(k,a[k]);svg.appendChild(e);return e}
 if(M.stress&&M.stress[0]){var a=Date.parse(M.stress[0]),z=Date.parse(M.stress[1]),t0=Date.parse(H.dates[0]),t1=Date.parse(H.dates[n-1]),w=Math.max(1,t1-t0);
  var xa=54+(a-t0)/w*(654),xz=54+(z-t0)/w*(654);if(xz>54&&xa<708)S('rect',{x:Math.max(54,xa),y:12,width:Math.max(2,xz-xa),height:300,fill:'#999',opacity:0.18})}
 for(i=0;i<=4;i++){var yv=lo+(hi-lo)*i/4;S('line',{x1:54,x2:708,y1:Y(yv),y2:Y(yv),stroke:'#8884','stroke-width':0.6});
  S('text',{x:48,y:Y(yv)+4,'text-anchor':'end','font-size':11,fill:'#888'}).textContent=f(yv,sp?0:1)}
 [0,Math.floor(n/2),n-1].forEach(function(j,k){S('text',{x:bx(j),y:334,'text-anchor':['start','middle','end'][k],'font-size':11,fill:'#888'}).textContent=H.dates[j]});
 function band(l,u,op){if(!l)return;var d='',m=0;for(i=0;i<n;i++)if(H[l][i]!=null&&H[u][i]!=null)d+=(m++?'L':'M')+bx(i).toFixed(1)+' '+Y(H[l][i]).toFixed(1);
  for(i=n-1;i>=0;i--)if(H[l][i]!=null&&H[u][i]!=null)d+='L'+bx(i).toFixed(1)+' '+Y(H[u][i]).toFixed(1);if(m)S('path',{d:d+'Z',fill:'#2a6fdb',opacity:op})}
 band(P[1],P[2],0.12);band(P[3],P[4],0.2);band(P[5],P[6],0.3);
 function line(k,c,da){var d='',m=0;for(i=0;i<n;i++)if(k[i]!=null)d+=(m++?'L':'M')+bx(i).toFixed(1)+' '+Y(k[i]).toFixed(1);if(d)S('path',{d:d,fill:'none',stroke:c,'stroke-width':1.6,'stroke-dasharray':da||'none'})}
 if(sp&&H.true_spread)line(H.true_spread,'#1a7f4b','5 3');line(H[P[0]],'#888');
 if(!sp)H.trades.forEach(function(t){var j=H.dates.indexOf(t[0]);if(j>=0)S('circle',{cx:bx(j),cy:Y(t[1]),r:2.6,fill:'#d9622b',opacity:0.85})});
 var cx=bx(idx);S('line',{x1:cx,x2:cx,y1:12,y2:312,stroke:'#888','stroke-width':1});
 if(H[P[0]][idx]!=null)S('circle',{cx:cx,cy:Y(H[P[0]][idx]),r:4.5,fill:'#fff',stroke:'#2a6fdb','stroke-width':2});
 $('leg').textContent='grey line: point estimate | blue bands: 80/90/95% intervals'+(sp&&H.true_spread?' | green dashed: true value (synthetic)':'')+' | grey block: stress window'}
function load(isin){cur=isin;ok();$('q').value=isin;api('/api/history?isin='+encodeURIComponent(isin)).then(function(h){H=h;
 var s=$('dt');s.max=h.dates.length-1;idx=h.dates.length-1;s.value=idx;chart();show()}).catch(fail)}
function rowAt(i){var r={};Object.keys(H).forEach(function(k){if(Array.isArray(H[k])&&H[k].length===H.dates.length&&k!=='trades')r[k]=H[k][i]});r.flags=H.flags[i];return r}
function show(){if(!H||!H.dates.length)return;$('dlab').textContent=H.dates[idx];$('dt').value=idx;chart();card($('card'),rowAt(idx));
 clearTimeout(timer);timer=setTimeout(whatif,80)}
function whatif(){var sh=$('shock').value;$('shl').textContent=(sh>0?'+':'')+sh;
 api('/api/whatif?isin='+encodeURIComponent(cur)+'&as_of='+H.dates[idx]+'&base='+H.spread_bps[idx]+'&shock='+sh+'&settle='+H.settle_date[idx]).then(function(w){ok();
  $('wi').textContent='Clean price '+f(w.clean_base,3)+' → '+f(w.clean_shocked,3)+' ('+(w.change>=0?'+':'')+f(w.change,3)+' per 100 face); yield '+f(w.yield_shocked_pct,3)+'%'}).catch(fail)}
function proof(){var b=$('proof');b.replaceChildren();b.appendChild(el('h3',null,'How good is it?'));var h=M.headline||{};
 b.appendChild(el('p',null,'Mean absolute error vs the true spread (bp): model '+f(h.gbm,1)+' | last trade '+f(h.carry,1)+' | matrix pricing '+f(h.matrix,1)+'.'));
 var c=M.coverage||{};b.appendChild(el('p',null,'Coverage of held-out trades: 80% interval '+f(c.static_80&&c.static_80,3)+' | 90% '+f(c.static_90,3)+' | 95% '+f(c.static_95,3)+' (targets 0.80 / 0.90 / 0.95).'));
 b.appendChild(el('h3',null,'Frozen model on shifted markets (no retraining)'));
 var sc=(M.scenarios||[]).filter(function(r){return !r.skipped});
 if(!sc.length){b.appendChild(el('p',{'class':'sub'},'No scenario results in this run.'))}else{
  var t=el('table'),r0=el('tr');['scenario','what changed','MAE model','MAE last trade','MAE matrix','90% cov frozen','90% cov ACI'].forEach(function(x,i){var th=el('th',null,x);if(i===1)th.style.textAlign='left';r0.appendChild(th)});t.appendChild(r0);
  sc.forEach(function(r){var tr=el('tr');[r.name,r.description,f(r.mae_vs_true.gbm,1),f(r.mae_vs_true.carry,1),f(r.mae_vs_true.matrix,1),f(r.coverage_90.frozen,3),f(r.coverage_90.aci,3)].forEach(function(x,i){var td=el('td',null,x);if(i===1)td.style.textAlign='left';tr.appendChild(td)});t.appendChild(tr)});b.appendChild(t)}
 if(M.has_report){var p=el('p');p.appendChild(el('a',{href:'/report',target:'_blank'},'Open the full backtest report'));b.appendChild(p)}}
function tab(n){['value','new','proof'].forEach(function(t){$('tab-'+t).classList.toggle('hide',t!==n)});
 [].forEach.call(document.querySelectorAll('nav button'),function(b){b.setAttribute('aria-selected',b.dataset.tab===n)});ok()}
[].forEach.call(document.querySelectorAll('nav button'),function(b){b.onclick=function(){tab(b.dataset.tab)}});
$('q').addEventListener('change',function(){var v=this.value.trim();if(v)load(v)});
$('dt').addEventListener('input',function(){idx=+this.value;show()});
$('mode').addEventListener('change',chart);$('shock').addEventListener('input',function(){if(H)whatif()});
$('n-dt').addEventListener('input',function(){$('n-dlab').textContent=M.dates[+this.value]});
$('n-go').addEventListener('click',function(){ok();var body={issuer_id:$('n-iss').value,years:$('n-yrs').value,coupon_rate:$('n-cpn').value,coupon_freq:$('n-frq').value,
 day_count:$('n-dc').value,issue_size_cr:$('n-size').value,seniority:$('n-sen').value,as_of:M.dates[+$('n-dt').value]};
 api('/api/new_bond',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}).then(function(r){
  card($('n-card'),r);var p=$('n-peers');p.replaceChildren();p.classList.remove('hide');p.appendChild(el('b',null,'Same issuer, same date (for comparison)'));
  var t=el('table'),h=el('tr');['ISIN','coupon','maturity','spread (bp)','90% interval','grade'].forEach(function(x){h.appendChild(el('th',null,x))});t.appendChild(h);
  (r.peers||[]).forEach(function(x){var tr=el('tr');[x.isin,f(x.term_sheet.coupon_rate)+'%',x.term_sheet.maturity_date,f(x.spread_bps),f(x.spread_lo_90)+' to '+f(x.spread_hi_90),x.grade].forEach(function(v){tr.appendChild(el('td',null,v))});t.appendChild(tr)});
  p.appendChild(t)}).catch(fail)});
api('/api/meta').then(function(m){M=m;var dl=$('isins');m.bonds.forEach(function(b){dl.appendChild(el('option',{value:b[0]},b[2]+' | '+b[3]+' | '+b[4]+'% | '+b[5]))});
 m.issuers.forEach(function(i){opt($('n-iss'),i[0],i[0]+' ('+i[1]+', '+i[2]+')')});m.day_counts.forEach(function(d){opt($('n-dc'),d)});m.seniorities.forEach(function(d){opt($('n-sen'),d)});
 var n=m.dates.length-1;$('n-dt').max=n;$('n-dt').value=n;$('n-dlab').textContent=m.dates[n];
 $('status').textContent=m.bonds.length+' bonds | '+m.dates[0]+' to '+m.dates[n];proof();load(m.showcase)}).catch(fail);
})();
"""

PAGE = (
    "<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
    f"<title>IlliquidIQ Valuation Studio</title><style>{CSS}</style></head><body>{BODY}<script>{JS}</script></body></html>"
)
