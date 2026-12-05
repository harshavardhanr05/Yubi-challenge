"""Static CSS, markup and vanilla JavaScript for the offline bond explorer inside report.html.

No build step, no network, no libraries: the page works by double-clicking the file.
"""

from __future__ import annotations

CSS = """
.xp{border:1px solid #e4e3df;border-radius:8px;padding:12px 16px;margin:1rem 0 2rem;background:#fff}
.xp h2{margin:.2rem 0 .6rem}.xp h3{margin:.6rem 0 .3rem;font-size:15px}
.xp-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px}
.xp input,.xp select,.xp button{font:inherit;padding:4px 8px;border:1px solid #c9c8c3;border-radius:6px;background:#fff}
.xp button{cursor:pointer}.xp button:focus-visible,.xp input:focus-visible,.xp select:focus-visible,
.xp tr:focus-visible{outline:2px solid #2a6fdb;outline-offset:1px}
.xp-main{display:flex;flex-wrap:wrap;gap:16px}.xp-chartbox{flex:2 1 520px;min-width:0}
.xp-detail{flex:1 1 280px;min-width:260px;font-size:13px}
#xp-chart{width:100%;height:auto;display:block;cursor:crosshair;background:#fcfcfb;border-radius:6px}
#xp-slider{width:100%}
.xp-leg{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:#52514e;margin:4px 0}
.xp-leg i{display:inline-block;width:12px;height:10px;margin-right:4px;vertical-align:-1px;border-radius:2px}
.xp-d{display:grid;grid-template-columns:auto 1fr;gap:2px 10px}.xp-d span:nth-child(odd){color:#52514e}
.xp-d span:nth-child(even){text-align:right;font-variant-numeric:tabular-nums}
.xp-g{display:inline-block;min-width:1.6em;text-align:center;border-radius:4px;color:#fff;font-weight:600;padding:0 4px}
.xp-gA{background:#1a7f4b}.xp-gB{background:#2a6fdb}.xp-gC{background:#b7791f}.xp-gD{background:#c0392b}
.xp-fl{margin:.2rem 0;padding-left:1.1rem}.xp-note{color:#52514e;font-size:12px;margin:.4rem 0}
.xp table{width:100%}.xp th{cursor:pointer;user-select:none;white-space:nowrap}.xp tbody tr{cursor:pointer}
.xp tbody tr:hover{background:#f0efec}.xp-sel{background:#e8f0fc}
"""

BODY = """
<section class="xp" id="xp" aria-label="Bond explorer">
<h2>Bond explorer</h2>
<p class="xp-note">Pick a bond and a date. Everything below is computed offline from this run's valuations;
nothing is fetched. Intervals are conformal prediction intervals for where the bond would trade. The y-axis
ignores the extreme 1% of values; anything beyond is clipped to the edge.</p>
<div class="xp-bar">
<label>Bond <input id="xp-q" list="xp-ids" placeholder="ISIN" size="16" autocomplete="off"></label>
<datalist id="xp-ids"></datalist>
<button id="xp-rand" type="button">Random bond</button>
<label>View <select id="xp-mode"><option value="spread">Spread (bp over G-sec)</option>
<option value="price">Clean price</option></select></label>
</div>
<div class="xp-main">
<div class="xp-chartbox">
<svg id="xp-chart" viewBox="0 0 720 340" role="img" aria-label="Valuation history with intervals"></svg>
<input id="xp-slider" type="range" min="0" max="0" value="0" aria-label="Valuation date">
<div class="xp-leg" id="xp-leg"></div>
</div>
<div class="xp-detail" id="xp-detail" aria-live="polite"></div>
</div>
<h3>Riskiest valuations <span class="xp-note">(click a row; click a header to sort)</span></h3>
<div class="xp-bar">
<label>Grade <select id="xp-fg"><option value="">all</option><option>A</option><option>B</option>
<option>C</option><option>D</option></select></label>
<label>Rating band <select id="xp-fr"><option value="">all</option></select></label>
<label>Flag <select id="xp-ff"><option value="">any</option></select></label>
<span class="xp-note" id="xp-count"></span>
</div>
<table id="xp-tbl"><thead></thead><tbody></tbody></table>
</section>
"""

JS = r"""
(function(){
var D=JSON.parse(document.getElementById('xp-data').textContent);
var $=function(i){return document.getElementById(i)};
var NS='http://www.w3.org/2000/svg';
function el(t,a,x){var e=document.createElement(t);if(a)for(var k in a)e.setAttribute(k,a[k]);
 if(x!=null)e.textContent=x;return e}
function se(t,a){var e=document.createElementNS(NS,t);for(var k in a)e.setAttribute(k,a[k]);return e}
function f(v,n){return v==null?'–':Number(v).toFixed(n==null?2:n)}
function rng(v,lo,hi,n){return f(v,n)+'  ['+f(lo,n)+', '+f(hi,n)+']'}
var ids=Object.keys(D.bonds).sort(),T=D.dates.map(function(d){return Date.parse(d)});
var t0=Math.min.apply(null,T),t1=Math.max.apply(null,T);
var cur=null,curId='',idx=0,mode='spread';
var W=720,H=340,L=54,R=12,P=12,B=28;
var SPREAD={pt:'s',lo:['lo95','lo90','lo80'],hi:['hi95','hi90','hi80'],tru:'t',trd:'y',unit:'bp'};
var PRICE={pt:'p',lo:['pl95','pl90','pl80'],hi:['ph95','ph90','ph80'],tru:'tp',trd:null,unit:''};
var OP=[0.12,0.2,0.32];
function X(i){return L+(T[cur.d[i]]-t0)/Math.max(1,t1-t0)*(W-L-R)}
function draw(){
 var b=cur,n=b.d.length,c=mode==='spread'?SPREAD:PRICE,svg=$('xp-chart'),i,k,vals=[];
 svg.replaceChildren();
 function see(a){for(var j=0;j<n;j++)if(a[j]!=null)vals.push(a[j])}
 see(b[c.pt]);see(b[c.lo[1]]);see(b[c.hi[1]]);if(c.tru)see(b[c.tru]);if(c.trd)see(b[c.trd]);
 vals.sort(function(u,v){return u-v});
 var lo=vals.length?vals[Math.floor(vals.length*0.01)]:0,hi=vals.length?vals[Math.ceil(vals.length*0.99)-1]:1;
 if(!(hi>lo)){lo-=1;hi+=1}
 var pad=(hi-lo)*0.06;lo-=pad;hi+=pad;
 function Y(v){v=Math.min(hi,Math.max(lo,v));return H-B-(v-lo)/(hi-lo)*(H-B-P)}
 if(D.stress){var a=L+(Date.parse(D.stress[0])-t0)/Math.max(1,t1-t0)*(W-L-R),
  z=L+(Date.parse(D.stress[1])-t0)/Math.max(1,t1-t0)*(W-L-R);
  svg.appendChild(se('rect',{x:a,y:P,width:Math.max(1,z-a),height:H-B-P,fill:'#999',opacity:0.15}))}
 for(k=0;k<=4;k++){var yv=lo+(hi-lo)*k/4,yy=Y(yv);
  svg.appendChild(se('line',{x1:L,x2:W-R,y1:yy,y2:yy,stroke:'#e4e3df'}));
  var tx=se('text',{x:L-6,y:yy+4,'text-anchor':'end','font-size':11,fill:'#52514e'});
  tx.textContent=f(yv,mode==='spread'?0:1);svg.appendChild(tx)}
 for(k=0;k<=5;k++){var tt=t0+(t1-t0)*k/5,xx=L+(tt-t0)/Math.max(1,t1-t0)*(W-L-R);
  var tl=se('text',{x:xx,y:H-8,'text-anchor':'middle','font-size':11,fill:'#52514e'});
  tl.textContent=new Date(tt).toISOString().slice(0,10);svg.appendChild(tl)}
 var q=[];for(i=0;i<n;i++)if(b[c.lo[0]][i]!=null&&b[c.hi[0]][i]!=null)q.push(i);
 for(k=0;k<3;k++){var A=b[c.lo[k]],Z=b[c.hi[k]],dd='';
  q.forEach(function(j,m){dd+=(m?'L':'M')+X(j).toFixed(1)+' '+Y(A[j]).toFixed(1)});
  for(var m=q.length-1;m>=0;m--)dd+='L'+X(q[m]).toFixed(1)+' '+Y(Z[q[m]]).toFixed(1);
  if(q.length)svg.appendChild(se('path',{d:dd+'Z',fill:'#2a6fdb',opacity:OP[k]}))}
 function line(a,col,dash,w){var d='',m=0;for(var j=0;j<n;j++){if(a[j]==null)continue;
  d+=(m++?'L':'M')+X(j).toFixed(1)+' '+Y(a[j]).toFixed(1)}
  if(d)svg.appendChild(se('path',{d:d,fill:'none',stroke:col,'stroke-width':w,'stroke-dasharray':dash||'none'}))}
 if(c.tru)line(b[c.tru],'#1a7f4b','5 3',1.6);
 line(b[c.pt],'#0b0b0b',null,1.6);
 if(c.trd)for(i=0;i<n;i++)if(b[c.trd][i]!=null)
  svg.appendChild(se('circle',{cx:X(i),cy:Y(b[c.trd][i]),r:2.6,fill:'#d9622b',opacity:0.85}));
 if(b[c.pt][idx]!=null){svg.appendChild(se('line',{x1:X(idx),x2:X(idx),y1:P,y2:H-B,stroke:'#0b0b0b','stroke-width':1}));
  svg.appendChild(se('circle',{cx:X(idx),cy:Y(b[c.pt][idx]),r:4.5,fill:'#fff',stroke:'#0b0b0b','stroke-width':2}))}
 legend(c);detail();$('xp-slider').value=idx;
 [].forEach.call($('xp-tbl').tBodies[0].rows,function(r){
  r.classList.toggle('xp-sel',r.dataset.id===curId&&+r.dataset.i===idx)})}
function legend(c){var lg=$('xp-leg');lg.replaceChildren();
 function item(col,txt,op){var s=el('span');var i=el('i');i.style.background=col;if(op)i.style.opacity=op;
  s.appendChild(i);s.appendChild(document.createTextNode(txt));lg.appendChild(s)}
 item('#0b0b0b','point estimate');item('#2a6fdb','80% interval',0.55);item('#2a6fdb','90%',0.35);item('#2a6fdb','95%',0.2);
 if(c.tru)item('#1a7f4b','true value (synthetic)');if(c.trd)item('#d9622b','observed trades');
 if(D.stress)item('#999','stress window',0.4)}
function grade(g){var s=el('span',{'class':'xp-g xp-g'+g},g);return s}
function detail(){var b=cur,i=idx,box=$('xp-detail');box.replaceChildren();
 box.appendChild(el('h3',null,curId+'  ·  '+D.dates[b.d[i]]));
 var meta=el('div',{'class':'xp-note'},b.r+' · '+b.x+' · '+b.l+' liquidity');box.appendChild(meta);
 var g=el('div',{'class':'xp-d'});
 function row(k,v){g.appendChild(el('span',null,k));var s=el('span');
  if(v&&v.nodeType)s.appendChild(v);else s.textContent=v;g.appendChild(s)}
 row('Confidence grade',grade(b.g[i]));
 row('Spread (bp)',f(b.s[i]));
 row('  80% interval',f(b.lo80[i])+' to '+f(b.hi80[i]));
 row('  90% interval',f(b.lo90[i])+' to '+f(b.hi90[i]));
 row('  95% interval',f(b.lo95[i])+' to '+f(b.hi95[i]));
 row('Yield (%)',f(b.yl[i],3));
 row('Clean price',f(b.p[i],3));
 row('  80% interval',f(b.pl80[i],3)+' to '+f(b.ph80[i],3));
 row('  90% interval',f(b.pl90[i],3)+' to '+f(b.ph90[i],3));
 row('  95% interval',f(b.pl95[i],3)+' to '+f(b.ph95[i],3));
 row('Modified duration',f(b.du[i],3));row('DV01 (per 100 face)',f(b.dv[i],4));
 row('Days since own trade',b.ds[i]==null||b.ds[i]<0?'never':f(b.ds[i],0));
 row('Comparables used',f(b.nc[i],0));
 row('True spread (bp)',f(b.t[i]));row('Observed trade (bp)',f(b.y[i]));
 box.appendChild(g);
 box.appendChild(el('h3',null,'Why this grade'));
 box.appendChild(el('div',{'class':'xp-note'},D.grades[b.g[i]]));
 var fl=b.f[i];box.appendChild(el('h3',null,fl.length?'Flags':'Flags: none'));
 if(fl.length){var ul=el('ul',{'class':'xp-fl'});fl.forEach(function(j){var li=el('li');
  li.appendChild(el('b',null,D.flags[j][0]));li.appendChild(document.createTextNode(': '+D.flags[j][1]));
  ul.appendChild(li)});box.appendChild(ul)}}
function pick(id,i){if(!D.bonds[id])return;cur=D.bonds[id];curId=id;idx=i==null?cur.d.length-1:i;
 $('xp-q').value=id;$('xp-slider').max=cur.d.length-1;draw()}
var ALL=[];ids.forEach(function(id){var b=D.bonds[id];for(var i=0;i<b.d.length;i++)
 ALL.push({id:id,i:i,g:b.g[i],w:b.hi90[i]==null?-1:b.hi90[i]-b.lo90[i],s:b.s[i],n:b.f[i].length,
  date:D.dates[b.d[i]],r:b.r,f:b.f[i].map(function(j){return D.flags[j][0]})})});
var COLS=[['Bond','id'],['Date','date'],['Grade','g'],['90% width (bp)','w'],['Spread (bp)','s'],['Flags','n']];
var SHORT=function(x){return x.f.length?x.f.join(', '):'none'};
var sort={k:'w',d:-1};
function table(){
 var g=$('xp-fg').value,r=$('xp-fr').value,fl=$('xp-ff').value;
 var rows=ALL.filter(function(x){return(!g||x.g===g)&&(!r||x.r===r)&&(!fl||x.f.indexOf(fl)>=0)});
 rows.sort(function(a,b){var u=a[sort.k],v=b[sort.k];return(u<v?-1:u>v?1:0)*sort.d||(a.id<b.id?-1:1)});
 $('xp-count').textContent=rows.length+' valuations match; showing '+Math.min(25,rows.length);
 var th=$('xp-tbl').tHead;th.replaceChildren();var tr=el('tr');
 COLS.forEach(function(c){var h=el('th',{tabindex:0},c[0]+(sort.k===c[1]?(sort.d<0?' ▼':' ▲'):''));
  function go(){sort.d=sort.k===c[1]?-sort.d:-1;sort.k=c[1];table()}
  h.onclick=go;h.onkeydown=function(e){if(e.key==='Enter')go()};tr.appendChild(h)});th.appendChild(tr);
 var tb=$('xp-tbl').tBodies[0];tb.replaceChildren();
 rows.slice(0,25).forEach(function(x){var t=el('tr',{tabindex:0});t.dataset.id=x.id;t.dataset.i=x.i;
  [x.id,x.date,null,f(x.w),f(x.s),SHORT(x)].forEach(function(v,j){var td=el('td');
   if(j===2)td.appendChild(grade(x.g));else td.textContent=v;if(j===5)td.style.cssText='text-align:left;font-size:11px';t.appendChild(td)});
  function go(){pick(x.id,x.i);$('xp').scrollIntoView({behavior:'smooth',block:'start'})}
  t.onclick=go;t.onkeydown=function(e){if(e.key==='Enter')go()};tb.appendChild(t)})}
$('xp-chart').addEventListener('click',function(e){var r=this.getBoundingClientRect(),
 px=(e.clientX-r.left)/r.width*W,best=0,bd=1e18;
 for(var i=0;i<cur.d.length;i++){var d=Math.abs(X(i)-px);if(d<bd){bd=d;best=i}}idx=best;draw()});
$('xp-slider').addEventListener('input',function(){idx=+this.value;draw()});
$('xp-mode').addEventListener('change',function(){mode=this.value;draw()});
$('xp-q').addEventListener('change',function(){pick(this.value.trim())});
$('xp-rand').addEventListener('click',function(){pick(ids[Math.floor(Math.random()*ids.length)])});
['xp-fg','xp-fr','xp-ff'].forEach(function(i){$(i).addEventListener('change',table)});
var dl=$('xp-ids');ids.forEach(function(id){dl.appendChild(el('option',{value:id}))});
var bands={};ids.forEach(function(id){bands[D.bonds[id].r]=1});
Object.keys(bands).sort().forEach(function(r){$('xp-fr').appendChild(el('option',null,r))});
D.flags.forEach(function(x){$('xp-ff').appendChild(el('option',null,x[0]))});
var best=ids[0],bn=-1;ids.forEach(function(id){var c=D.bonds[id].y.filter(function(v){return v!=null}).length;
 if(c>bn){bn=c;best=id}});
table();pick(best);
})();
"""
