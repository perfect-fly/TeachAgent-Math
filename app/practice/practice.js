'use strict';
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const pct = x => Math.round(x*100)+'%';
const tokenKey = 'teachagent.v3.profile';
let bankPage=0, bankKp=null, bankLoaded=false;
let token = localStorage.getItem(tokenKey), profile, current, selected, busy=false, matches=[];
const clean = t => esc(t.replace(/<!--[\s\S]*?-->/g,'').replace(/\*\*/g,'').replace(/^#+ +/gm,'').trim());
async function api(path,data){
  const res=await fetch(path,{method:data===undefined?'GET':'POST',
    headers:{'Content-Type':'application/json','X-Practice-Key':token||''},
    body:data===undefined?undefined:JSON.stringify(data)});
  const payload=await res.json();
  if(!res.ok){
    if(res.status===401){localStorage.removeItem(tokenKey); throw Error('本机档案已失效，请刷新页面。');}
    throw Error(payload.detail||'操作失败');
  }
  return payload;
}
async function task(fn){
  if(busy)return;
  busy=true;
  $('notice').hidden=true;
  try{await fn();}
  catch(e){
    $('notice').hidden=false;
    $('notice').textContent=e instanceof TypeError?'本机服务连接异常，请重新启动练习窗口并刷新页面。':e.message;
    $('notice').scrollIntoView({block:'nearest'});
    console.error(e);
  }finally{busy=false;}
}
function progress(){
  const h=profile.history;
  const ind=h.filter(x=>x.independent);
  const right=ind.filter(x=>x.correct).length;
  const percent=ind.length?pct(right/ind.length):'—';
  $('stats').textContent=profile.total+' 道练习 · '+profile.kp_count+' 个知识点';
  $('progress').innerHTML='<h2>我的练习</h2><div class="summary"><div class="ring" style="--percent:'+
    (ind.length?percent:'0%')+'"><span>'+percent+'</span></div><div><div class="subtle">独立答对</div><strong>'+
    right+'</strong> / '+ind.length+' 题</div></div><p class="subtle">已作答 '+h.filter(x=>x.choice).length+
    ' 题，独立作答 '+ind.length+' 题。提示后作答或直接看解析不计入掌握度。</p>';
  const seen=profile.skills.filter(s=>s.n).sort((a,b)=>a.p-b.p);
  $('skills').innerHTML='<h2>掌握度估计</h2><p class="subtle">根据独立作答更新，样本少时仅供参考。</p>'+
    (seen.map(s=>'<button class="item" data-train="'+s.id+'"><div class="row">'+esc(s.name)+'<b>'+pct(s.p)+
    '</b></div><div class="track"><div style="width:'+pct(s.p)+'"></div></div><span class="subtle">'+s.n+
    ' 次独立作答 · 点击练习</span></button>').join('')||'<p>完成一次独立作答后开始估计。</p>');
}
function splitChoices(q){
  const matches=[...q.matchAll(/(?:^|\s)(?:[（(]([ABCD])[)）]|([ABCD])[．.、:：])/g)];
  if(matches.length!==4||matches.map(m=>m[1]||m[2]).join('')!=='ABCD')return [q,['','','','']];
  const trim=t=>t.trim().replace(/\n\s*-\s*$/,'').replace(/\\\\$/,'').trim();
  return [trim(q.slice(0,matches[0].index)),matches.map((m,i)=>trim(q.slice(m.index+m[0].length,matches[i+1]?.index)))];
}
async function render(q){
  current=q;
  selected=null;
  const info=profile.skills.find(s=>s.id===q.kp);
  const r=q.result;
  const [stem,options]=splitChoices(q.question);
  $('heading').textContent=r?'回看这道题':q.challenge?'同一考点，换个角度':(profile.history.length?'继续练习':'从一道题开始');
  const container=$('problem');
  if(window.MathJax?.typesetClear)MathJax.typesetClear([container]);
  const choices=options.map((o,i)=>{
    const a='ABCD'[i];
    const cls=r?(a===r.answer?'good':a===r.choice?'bad':''):'';
    return '<button class="option '+cls+'" data-answer="'+a+'" aria-pressed="false" '+(r?'disabled':'')+
      '><b>'+a+'</b><span class="math">'+clean(o)+'</span></button>';
  }).join('');
  const source=q.source.split('/').pop().replace(/_含解析\.md$/,'').replace(/_数学真题_?/,' 年 ').replaceAll('_',' ');
  const hints=q.hints.map((text,i)=>'<div class="callout"><h3>'+(i?'第二步 · 关键提示':'第一步 · 想一想')+
    '</h3><div class="math">'+clean(text)+'</div></div>').join('');
  const micro=q.micro?'<div class="callout"><h3>核对中间步骤</h3><p>'+esc(q.micro)+'</p>'+
    '<label>填入整数 <input type="number" id="stepvalue" min="-9999" max="9999" step="1" required></label> '+
    '<button id="checkstep" type="button">核对</button><p role="status" id="stepresult"></p></div>':'';
  let feedback='';
  if(r){
    const summary=r.choice?(r.correct?'答对了':'再看一下这一步'):'参考解析';
    const msg=r.independent?'本次掌握度估计从 '+pct(r.before)+' 更新到 '+pct(r.after)+'。':
      (r.choice?'本次使用了提示，掌握度保持不变。':'直接查看解析，未记为答错。');
    feedback='<div class="callout '+(r.choice&&!r.correct?'wrong':'')+'"><h2>'+summary+'</h2><p>'+
      (r.choice?'你的选项 <b>'+r.choice+'</b>　':'')+'参考答案 <b>'+r.answer+'</b></p><div class="math">'+
      clean(r.feedback)+'</div><h3>原题解析</h3><div class="math">'+clean(r.solution)+'</div>'+(r.reflection?'<h3>再想一步</h3><p>'+esc(r.reflection)+'</p>':'')+'<p class="subtle">'+msg+'</p></div>';
  }
  let actions=r?'<button data-train="'+q.kp+'">同类再练</button><button class="primary" id="next">下一道推荐题 →</button>':
    (q.challenge?'<button id="skip">跳过挑战</button>':'')+
    (q.level<2?'<button id="hint">'+(q.level===1?'再给一步提示':'给我一点提示')+'</button>':'')+
    (!q.level&&q.recommended===2?'<button id="keyhint">建议看关键一步</button>':'')+
    '<button class="link" id="reveal">查看解析</button><button class="primary" id="submit" disabled>提交答案</button>';
  container.innerHTML='<div class="row"><span class="tag">'+(q.challenge?'分析挑战 · 可跳过':'单选题')+'</span><span class="subtle">'+esc(source)+
    ' · 第 '+esc(q.qno)+' 题　 难度 '+q.difficulty+' / 5</span></div><div class="math prompt">'+clean(stem)+
    '</div><div class="choices">'+choices+'</div>'+hints+micro+feedback+'<div class="controls">'+actions+'</div>';
  $('insights').innerHTML='<div class="row"><h2>练习建议</h2><span class="tag">'+q.bloom+'</span></div><p>'+esc(q.reason)+
    '</p>'+(q.challenge?'<div class="callout">应用 ✓　→　分析挑战<br>跳过不会记为答错。</div>':'')+'<h3>'+esc(q.name)+'</h3>'+(info?.n?'<div class="track"><div style="width:'+pct(info.p)+'"></div></div>'+
    '<span class="subtle">掌握度估计 '+pct(info.p)+' · '+info.n+' 次独立作答</span>':'<p class="subtle">暂无独立作答记录</p>')+
    '<p class="subtle">'+(q.parents.length?'先修知识　'+esc(q.parents.map(x=>x.name).join('、')):'所属板块　'+esc(q.block))+
    '</p><button class="link" data-map="'+q.kp+'">在知识图谱中查看 →</button>';
  if(window.MathJax?.typesetPromise)await MathJax.typesetPromise([container]);
}
async function refresh(){
  profile=await api('profile');
  progress();
  records();
}
async function next(kp,skip_id){
  const q=await api('start',{kp:kp||null,skip_id});
  $('topic').value=kp||'';
  location.hash='practice';
  await render(q);
  window.scrollTo(0,0);
}
async function act(action,choice,id=current.id){
  const q=await api('action',{id,action,choice});
  if(q.result)await refresh();
  await render(q);
  location.hash='practice';
  if(action==='review')window.scrollTo(0,0);
  else $('problem').lastElementChild.scrollIntoView({block:'nearest'});
}
function records(){
  const points=profile.history.filter(x=>x.independent).reverse();
  if(points.length>1){
    const timeline=points.map((_,i)=>points.slice(Math.max(0,i-4),i+1)).map(group=>group.filter(x=>x.correct).length/group.length);
    const coords=timeline.map((p,i)=>[8+584*i/(timeline.length-1),84-76*p]);
    $('trend').innerHTML='<p class="subtle">独立作答正确率趋势 · 最近 5 次滚动平均</p>'+
      '<svg role="img" aria-label="滚动平均正确率，当前 '+pct(timeline.at(-1))+'" viewBox="0 0 600 96" style="display:block;width:100%">'+
      '<path d="M8 8 H592 M8 46 H592 M8 84 H592" stroke="#dfe8e1" fill="none"/>'+
      '<polyline fill="none" stroke="#106653" stroke-width="2.7" points="'+coords.map(x=>x.join(',')).join(' ')+'"/>'+
      '<circle cx="592" cy="'+coords.at(-1)[1]+'" r="5" fill="#106653"/></svg>'+
      '<div class="row subtle"><span>第 1 题</span><span>第 '+timeline.length+' 题 · '+pct(timeline.at(-1))+'</span></div>';
  }else $('trend').textContent='';
  const items=profile.history.filter(x=>!$('mistakes').checked||x.correct===0);
  $('records').innerHTML=items.map((r,i)=>{
    const status=r.choice?(r.correct?'答对':'答错'):'看解析';
    return '<button class="item" data-review="'+r.id+'"><div class="row"><b>'+esc(r.name)+(r.challenge?' · 分析挑战':'')+'</b><span class="'+
      (r.correct===0?'danger':'')+'">'+status+'　›</span></div><div class="subtle">'+
      esc(r.year)+' 年 · 第 '+esc(r.qno)+' 题　'+(r.independent?'独立作答':'提示 L'+r.level)+'　'+
      new Date(r.created.replace(' ','T')+'Z').toLocaleString('zh-CN')+'</div></button>';
  }).join('')||'<p class="subtle">还没有符合条件的作答记录。</p>';
}
async function bank(page=0){
  const params=new URLSearchParams({term:$('keywords').value,page});
  if(bankKp)params.set('kp',bankKp.id);
  if($('year').value)params.set('year',$('year').value);
  const data=await api('bank?'+params);
  const box=$('bankitems');
  bankPage=page;
  bankLoaded=true;
  $('bankcount').textContent=(bankKp?bankKp.name+' · ':'')+'找到 '+data.total.toLocaleString()+' 道题';
  $('previous').disabled=page===0;
  $('more').disabled=(page+1)*8>=data.total;
  $('pages').textContent=data.total?'第 '+(page+1)+' / '+Math.ceil(data.total/8)+' 页':'';
  if(window.MathJax?.typesetClear)MathJax.typesetClear([box]);
  box.innerHTML=data.rows.map(q=>{
    const source=q.source.split('/').pop().replace(/_含解析\.md$/,'').replace(/_数学真题_?/,' 年 ').replaceAll('_',' ');
    return '<article><div class="row"><h3>'+esc(source)+' · 第 '+q.qno+' 题</h3>'+
      '<span class="subtle">'+esc([q.qtype,q.bloom,...q.flags].join(' · '))+'</span></div>'+
      '<div class="math">'+clean(q.question)+'</div><div class="row"><div>'+
      q.labels.map(k=>'<button class="link" data-map="'+k.id+'">'+esc(k.name)+'</button>').join('')+
      '</div><button data-solution="'+q.id+'">查看答案和解析</button></div><div id="view-'+q.id+'" hidden></div></article>';
  }).join('')||'<article>没有匹配题目。可减少关键词，或尝试其他年份。</article>';
  if(window.MathJax?.typesetPromise)await MathJax.typesetPromise([box]);
  window.scrollTo(0,0);
}
async function openSolution(b){
  const uid=b.dataset.solution;
  const target=$('view-'+uid);
  if(!target.childNodes.length){
    if(!current?.result&&current?.qid===uid&&!confirm('这也是当前练习题。查看解析会结束本次练习，继续吗？'))return;
    const d=await api('solution',{qid:uid});
    target.innerHTML='<div class="callout"><h3>参考答案</h3><div class="math">'+clean(d.answer||'参见解析')+
      '</div><h3>解题过程</h3><div class="math">'+clean(d.solution||'原始材料未提供解析。')+'</div></div>';
    await refresh();
    if(!current?.result&&!profile.active)await render(await api('start',{}));
  }
  target.hidden=!target.hidden;
  b.textContent=target.hidden?'查看答案和解析':'收起解析';
  if(!target.hidden&&window.MathJax?.typesetPromise)await MathJax.typesetPromise([target]);
}
function route(){
  const page=['history','graph','bank'].includes(location.hash.slice(1))?location.hash.slice(1):'practice';
  for(const id of ['practice','graph','history','bank'])$(id).hidden=page!==id;
  document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+page));
  if(page==='bank'&&!bankLoaded&&!busy)task(()=>bank());
  if(page==='graph'&&!matches.length&&!busy)task(()=>search(current?.kp||'函数'));
}
async function search(term){
  matches=await api('graph?term='+encodeURIComponent(term));
  $('matches').innerHTML=matches.map((s,i)=>'<button class="item" data-index="'+i+'">'+esc(s.name)+
    '<br><span class="subtle">'+s.stage+' · '+esc(s.block)+'</span></button>').join('')||'没有匹配项';
  showNode(0);
}
function showNode(i){
  const s=matches[i];
  if(!s){$('map').textContent='试试搜索「函数」「数列」或「导数」。';return;}
  document.querySelectorAll('[data-index]').forEach(b=>b.classList.toggle('isactive',Number(b.dataset.index)===i));
  const branches=d=>s.links.filter(x=>x.direction===d).map(x=>'<button data-map="'+x.id+'">'+esc(x.name)+
     (x.stage!==s.stage?' · '+x.stage:'')+'</button>').join('')||'<p class="subtle">暂无关联</p>';
  $('map').innerHTML='<div class="row"><h2>'+esc(s.name)+'</h2><span class="tag">'+s.stage+'</span></div>'+
    '<p class="subtle">'+esc(s.block)+'</p><div class="flow"><div><span class="subtle">直接先修</span>'+branches('prev')+
    '</div><em>→</em><div class="node">'+esc(s.name)+'</div><em>→</em><div><span class="subtle">后续知识</span>'+
    branches('next')+'</div></div><p class="subtle">点击相邻知识点可沿关系继续查看。先修建议来自课程规则，仍在复核。</p><br>'+
    '<button data-bank="'+s.id+'">查看相关真题</button>　'+(s.available?'<button class="primary" data-train="'+s.id+'">练习这个知识点</button>':'<span class="tag">该知识点暂无自动判分练习</span>');
}
document.addEventListener('click',e=>{
  const b=e.target.closest('button');
  if(!b||b.disabled||busy)return;
  const d=b.dataset;
  if(d.answer){
    selected=d.answer;
    document.querySelectorAll('[data-answer]').forEach(x=>{
      x.classList.toggle('selected',x===b);x.setAttribute('aria-pressed',x===b?'true':'false');
    });
    $('submit').disabled=false;
  }else if(d.bank)task(async()=>{
    bankKp=matches.find(k=>k.id===d.bank);
    $('keywords').value='';$('year').value='';location.hash='bank';await bank();
  });
  else if(d.solution)task(()=>openSolution(b));
  else if(b.id==='previous')task(()=>bank(bankPage-1));
  else if(b.id==='more')task(()=>bank(bankPage+1));
  else if(b.id==='showall')task(async()=>{bankKp=null;$('library').reset();await bank();});
  else if(d.train)task(()=>next(d.train));
  else if(d.review)task(()=>act('review',undefined,d.review));
  else if(d.map)task(async()=>{location.hash='graph';$('term').value='';await search(d.map);});
  else if(d.index!==undefined)showNode(Number(d.index));
  else if(b.id==='checkstep')task(async()=>{
    const field=$('stepvalue');
    if(!field.reportValidity())return;
    const result=await api('step',{id:current.id,value:field.valueAsNumber});
    $('stepresult').textContent=result.message;
  });
  else if(b.id==='submit')task(()=>act('submit',selected));
  else if(b.id==='hint')task(()=>act(current.level?'hint2':'hint1'));
  else if(b.id==='keyhint')task(()=>act('hint2'));
  else if(b.id==='skip')task(()=>next(null,current.id));
  else if(b.id==='reveal'&&confirm('直接查看答案和解析？本题将不计入独立作答。'))task(()=>act('reveal'));
  else if(b.id==='next')task(()=>next());
  else if(b.id==='account')$('privacy').showModal();
  else if(b.id==='close')$('privacy').close();
  else if(b.id==='erase'&&confirm('确定清空当前档案吗？删除后无法恢复。'))task(async()=>{
    await api('erase',{});localStorage.removeItem(tokenKey);location.reload();
  });
  else if(b.id==='export'){
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([JSON.stringify({history:profile.history,skills:profile.skills},null,2)],{type:'application/json'}));
    a.download='TeachAgent-学习记录.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
});

$('library').onsubmit=e=>{e.preventDefault();task(()=>bank());};
$('topic').onchange=()=>task(()=>next($('topic').value));
$('finder').onsubmit=e=>{e.preventDefault();task(()=>search($('term').value));};
$('mistakes').onchange=records;
window.addEventListener('hashchange',route);
task(async()=>{
  if(!token){token=(await api('new',{})).token;localStorage.setItem(tokenKey,token);}
  await refresh();
  for(const y of profile.years)$('year').add(new Option(y+' 年',y));
  for(const s of profile.skills)$('topic').add(new Option(s.name+' · '+s.size+' 题',s.id));
  if(window.MathJax?.startup)await MathJax.startup.promise;
  await render(profile.active||await api('start',{}));
  route();
  if(location.hash==='#bank')await bank();
  if(location.hash==='#graph')await search(current.kp);
});
