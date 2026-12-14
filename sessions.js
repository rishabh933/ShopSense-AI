// Session replay and batch scoring use the same preprocessing as train.py.
// Arrays contain only the nine input fields. Revenue is kept outside the model.
const cutoff=D.scores[D.winner].threshold;
const headers=['ProductRelated','ProductRelated_Duration','Administrative','Informational','BounceRates','ExitRates','Weekend','VisitorType','Month'];
function encode(a){
 const x=[...a.slice(0,7),...D.visitors.map((_,j)=>+(j===a[7])),...D.months.map((_,j)=>+(j===a[8]))];
 if(D.scores[D.winner].extra)x.push(a[1]/Math.max(1,a[0]),a[0]+a[2]+a[3]);
 return x;
}
function predict(a){
 const x=encode(a);
 let total=0;
 for(const tree of D.trees){
  let node=tree[0];
  while(node[0]>=0)node=tree[Math.fround(x[node[0]])<=node[1]?node[2]:node[3]];
  total+=node[5];
 }
 return total/D.trees.length;
}
let session,unseen=[],revealed=false,manualSaved=null;
function nextCustomer(){
 if(!unseen.length)unseen=D.records.slice();
 const r=unseen.splice(Math.floor(Math.random()*unseen.length),1)[0];
 session={source:'UCI test set',id:r[0],a:r.slice(1,10),truth:r[10]};
 revealed=false;
 page(4);
}
function showCustomer(){
 const {a,source,id,truth}=session;
 const display=a.map((v,k)=>k>=6?options[k-6][v]:k===1?+(v/60).toFixed(2)+' min':k>=4?+(v*100).toFixed(3)+'%':String(v));
 current={...explain(encode(a)),display,x:encode(a)};
 const real=truth!==undefined;
 $('record').innerHTML='<div class="row"><h2>Session #'+id+'</h2><span class="pill">'+source+'</span></div>'+
 '<p class="caption">'+(real?'Random historical session · original CSV line '+id:'Uploaded session · input record '+id)+'</p>'+
 '<div class="facts">'+display.map((v,i)=>'<div><small>'+names[i]+'</small><b>'+v+'</b></div>').join('')+'</div>'+
 (real?'<button class="primary" onclick="nextCustomer()">Load real customer ↻</button> <button id="reveal" onclick="reveal()">Reveal outcome</button><div id="outcome" role="status"></div>':'<button onclick="page(5)">← Back to batch</button>')+
 '<div class="row"><small>'+(real?'Held out from training and tuning':'Scored locally on this device')+'</small><button class="link" onclick="downloadCSV()">Export CSV ↓</button></div>';
 render();
 if(real&&revealed)reveal();
}
function reveal(){
 revealed=true;
 const hit=Number(current.p>=cutoff)===session.truth;
 $('reveal').hidden=true;
 $('outcome').className='note '+(hit?'hit':'miss');
 $('outcome').innerHTML='<b>'+(hit?'Correct prediction':session.truth?'Missed purchase':'False alarm')+'</b> · Actual outcome &ndash; '+(session.truth?'Purchase':'No purchase')+'<br>The model used only browsing inputs. Revenue was withheld until this comparison.';
}
function csvDownload(name,text){
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([text],{type:'text/csv;charset=utf-8'}));
 a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2500);
}
function csvRow(a){
 return [...a.slice(0,6),a[6]?'TRUE':'FALSE',D.visitors[a[7]][0],D.months[a[8]][0]].join(',');
}
function sample(){
 return [headers.join(','),...D.records.slice(0,50).map(r=>csvRow(r.slice(1,10)))].join('\r\n');
}
// Comma-separated UTF-8 files with one record per line and optional quoted fields.
function splitCSV(line,n){
 const fields=[];let field='',quoted=false,closed=false;
 for(let i=0;i<line.length;i++){
  const c=line[i];
  if(quoted){
   if(c!=='"')field+=c;
   else if(line[i+1]==='"'){field+='"';i++}
   else {quoted=false;closed=true}
  }else if(c===','){fields.push(field.trim());field='';closed=false}
  else if(c==='"'&&!field.trim()&&!closed){quoted=true}
  else if(c==='"'||(closed&&c.trim()))throw Error('Invalid quotes on line '+n);
  else field+=c;
 }
 if(quoted)throw Error('Unclosed quote on line '+n);
 return fields.concat(field.trim());
}
let batch=[],batchIndex=0;
function parseCSV(text){
 const lines=text.replace(/^\uFEFF/,'').trim().split(/\r\n?|\n/);
 if(lines.length<2)throw Error('Include a header and at least one customer row.');
 const header=splitCSV(lines[0],1).map(h=>h.toLowerCase());
 const idx=headers.map(h=>header.indexOf(h.toLowerCase()));
 const missing=headers.filter((_,i)=>idx[i]<0);
 if(missing.length)throw Error('Missing columns – '+missing.join(', '));
 if(new Set(header).size!==header.length)throw Error('Remove duplicate column names.');
 const result=[];
 for(let n=1;n<lines.length;n++){
  if(!lines[n].trim())continue;
  if(result.length>=25000)throw Error('Please split the file into batches of 25,000 rows or fewer.');
  const fields=splitCSV(lines[n],n+1);
  if(fields.length!==header.length)throw Error('Column count mismatch on line '+(n+1));
  const a=idx.map((pos,k)=>{
   const str=fields[pos].toLowerCase();
   let v;
   if(k===6)v=['yes','true','1'].includes(str)?1:['no','false','0'].includes(str)?0:-1;
   else if(k>=7)v=(k===7?D.visitors:D.months).findIndex(([s])=>s.toLowerCase()===str);
   else if(/^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/.test(str))v=Number(str);
   if(!Number.isFinite(v)||v<0||(k<6&&v>D.ranges[k])||([0,2,3].includes(k)&&!Number.isInteger(v)))
    throw Error('Line '+(n+1)+' · Check '+headers[k]+(k<6?' (0 to '+D.ranges[k]+')':'. Use a category from the template.'));
   return v;
  });
  result.push({a,p:predict(a)});
 }
 if(!result.length)throw Error('No customer rows found.');
 return result;
}
function loadBatch(text){
 batch=[];batchIndex=0;$('results').innerHTML='';
 try{
  batch=parseCSV(text);
  $('notice').textContent='Scored '+batch.length.toLocaleString()+' sessions. Extra columns, including Revenue, are ignored.';
  showBatch(0);
 }catch(err){$('notice').textContent=err.message}
}
async function upload(file){
 if(!file)return;
 $('file').disabled=true;$('example').disabled=true;
 try{
  if(file.size>8000000)throw Error('Choose a CSV file under 8 MB.');
  $('notice').textContent='Reading CSV…';
  loadBatch(await file.text());
 }catch(err){batch=[];$('results').innerHTML='';$('notice').textContent=err.message}
 finally{$('file').value='';$('file').disabled=false;$('example').disabled=false}
}
function showBatch(start){
 batchIndex=start;
 const count=batch.filter(r=>r.p>=cutoff).length;
 const end=Math.min(start+10,batch.length);
 $('results').innerHTML=stats([['Sessions',batch.length],['Flagged',count],['Below cutoff',batch.length-count],['Mean estimate',pct(batch.reduce((sum,r)=>sum+r.p,0)/batch.length)]])+
 '<div class="card"><div class="row"><h2>Results</h2><button class="primary" onclick="exportBatch()">Download results ↓</button></div><div class="scroll"><table><tr><th>Record</th><th>Pages</th><th>Minutes</th><th>Exit rate</th><th>Probability</th><th>Prediction</th><th>SHAP</th></tr>'+
 batch.slice(start,end).map(({a,p},i)=>'<tr><td>#'+(start+i+1)+'</td><td>'+a[0]+'</td><td>'+(a[1]/60).toFixed(2)+'</td><td>'+pct(a[5])+'</td><td><b>'+pct(p)+'</b></td><td>'+(p>=cutoff?'Purchase':'No purchase')+'</td><td><button class="link" onclick="inspectRow('+(start+i)+')">Explain →</button></td></tr>').join('')+
 '</table></div><div class="row"><button onclick="showBatch(batchIndex-10)" '+(!start?'disabled':'')+'>Previous</button><small>'+(start+1)+'–'+end+' of '+batch.length+'</small><button onclick="showBatch(batchIndex+10)" '+(end>=batch.length?'disabled':'')+'>Next</button></div></div>';
}
function inspectRow(i){
 session={id:i+1,source:'Batch CSV',a:batch[i].a};revealed=false;page(4,true);
 window.scrollTo(0,0);
}
function exportBatch(){
 const lines=['Record,'+headers.join(',')+',Probability,Threshold,Prediction',...batch.map(({a,p},i)=>[i+1,csvRow(a),p,cutoff,p>=cutoff?'Purchase':'No purchase'].join(','))];
 csvDownload('ShopSense-results.csv',lines.join('\r\n'));
}
