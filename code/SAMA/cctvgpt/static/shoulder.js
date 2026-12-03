'use strict';
const settings=document.getElementById('shoulder-check').dataset;
const q=id=>document.getElementById(id);
const road=q('road'),ctx=road.getContext('2d'),img=new Image();
const empty=name=>({name,kind:'shoulder',side:'left',direction:'up',edge:[],outer:[],lane_limit:[]});
function fromSaved(value){
 const items=value?.regions || [value || {}];
 return items.map((item,i)=>({...empty('Region '+(i+1)),...item}));
}
let regions=fromSaved(JSON.parse(settings.calibration)),selected=0,active=!!settings.prior,loaded=false;
function options(){
 q('region').replaceChildren(...regions.map((region,i)=>new Option(region.name||'Unnamed region',String(i))));
 q('region').value=String(selected);
}
function edit(){
 const r=regions[selected];
 options();
 for(const k of ['name','kind','side','direction'])q(k).value=r[k];
 q('limit-label').hidden=r.kind==='island';
 if(r.kind==='island'&&boundary()==='lane_limit')document.querySelector('input[value=edge]').checked=true;
 paint();
}
function boundary(){return document.querySelector('input[name=boundary]:checked').value}
function paint(){
 for(const id of ['region','name','kind','side','direction','undo','reset','preset'])if(q(id))q(id).disabled=active;
 q('add').disabled=active||regions.length>=8;q('remove').disabled=active||regions.length===1;
 q('run').disabled=active||!loaded||regions.some(r=>!r.name.trim()||r.edge.length<2||r.outer.length<2||r.lane_limit.length===1);
 if(!loaded)return;
 ctx.drawImage(img,0,0,road.width,road.height);
 const order=regions.map((_,i)=>i).filter(i=>i!==selected).concat(selected);
 for(const i of order){
  ctx.globalAlpha=i===selected?1:.48;
  for(const [key,color] of [['edge','#ffe142'],['outer','#59bdff'],['lane_limit','#dd9be7']]){
   const points=regions[i][key];
   ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=i===selected?3:2;ctx.beginPath();
   points.forEach(([x,y],j)=>j?ctx.lineTo(x*road.width,y*road.height):ctx.moveTo(x*road.width,y*road.height));ctx.stroke();
   if(i===selected)for(const [x,y] of points){ctx.beginPath();ctx.arc(x*road.width,y*road.height,3,0,2*Math.PI);ctx.fill();}
  }
 }
 ctx.globalAlpha=1;
 const r=regions[selected];
 q('points').textContent=r.edge.length+' lane-side points · '+r.outer.length+' outside-edge points'+(r.lane_limit.length?' · '+r.lane_limit.length+' traffic-lane limit points':'');
}
q('region').onchange=e=>{selected=Number(e.target.value);edit()};
q('name').oninput=e=>{regions[selected].name=e.target.value;options();paint()};
for(const key of ['kind','direction','side'])q(key).onchange=e=>{
 regions[selected][key]=e.target.value;
 if(key==='kind'&&e.target.value==='island')regions[selected].lane_limit=[];
 edit();
};
q('add').onclick=()=>{
 let i=regions.length+1;
 while(regions.some(r=>r.name==='Region '+i))i++;
 regions.push(empty('Region '+i));selected=regions.length-1;edit();
};
q('remove').onclick=()=>{regions.splice(selected,1);selected=Math.min(selected,regions.length-1);edit()};
if(q('preset'))q('preset').onclick=()=>{regions=fromSaved(JSON.parse(settings.preset));selected=0;edit()};
img.onload=()=>{loaded=true;road.height=Math.round(road.width*img.height/img.width);paint()};
img.onerror=()=>{q('feedback').textContent='Frame zero is unavailable.'};
img.src=settings.source;edit();
road.addEventListener('click',e=>{
 if(!loaded||active)return;
 const bounds=road.getBoundingClientRect(),points=regions[selected][boundary()];
 if(points.length>=20)return;
 points.push([Math.min(1,Math.max(0,(e.clientX-bounds.left)/bounds.width)),Math.min(1,Math.max(0,(e.clientY-bounds.top)/bounds.height))]);paint();
});
q('undo').onclick=()=>{regions[selected][boundary()].pop();paint()};
q('reset').onclick=()=>{for(const k of ['edge','outer','lane_limit'])regions[selected][k]=[];paint()};
async function poll(id){
 try{
  const response=await fetch('/api/jobs/'+encodeURIComponent(id)),job=await response.json();
  if(!response.ok)throw Error(job.error||'Unable to read job');
  if(job.status==='completed'){location.reload();return}
  if(job.status==='failed')throw Error(job.error||'Shoulder check failed');
  q('feedback').textContent=job.stage;setTimeout(()=>poll(id),2500);
 }catch(e){q('feedback').textContent=e.message;active=false;paint()}
}
q('run').onclick=async()=>{
 active=true;paint();q('feedback').textContent='Checking road regions…';
 try{
  const response=await fetch(settings.endpoint,{method:'POST',headers:{'Content-Type':'application/json','X-CSRF-Token':settings.csrf},body:JSON.stringify({regions})});
  const job=await response.json();
  if(!response.ok)throw Error(job.error||'Unable to queue check');
  poll(job.job_id);
 }catch(e){q('feedback').textContent=e.message;active=false;paint()}
};
if(settings.prior)poll(settings.prior);

for(const form of document.querySelectorAll('.sequence-chat')){
 form.addEventListener('submit',async e=>{
  e.preventDefault();
  const field=form.elements.question,question=field.value.trim(),status=form.querySelector('[role=status]'),button=form.querySelector('button');
  if(!question||button.disabled)return;
  button.disabled=true;
  status.textContent='Sending the selected sequence to SAMA…';
  try{
   const sequence={job_id:form.dataset.job,region:Number(form.dataset.region),event:Number(form.dataset.event)};
   const response=await fetch(settings.chat,{method:'POST',headers:{'Content-Type':'application/json','X-CSRF-Token':settings.csrf},body:JSON.stringify({question,answer_mode:'model',shoulder_sequence:sequence,use_track_measurements:form.elements.measurements.checked})});
   const body=await response.json();
   if(!response.ok)throw Error(body.error||'Unable to submit the question.');
   if(body.answer){status.textContent=body.answer;return}
   for(;;){
    const check=await fetch('/api/jobs/'+encodeURIComponent(body.job_id)),job=await check.json();
    if(!check.ok||job.status==='failed')throw Error(job.error||'The model could not answer.');
    if(job.status==='completed'){status.textContent=job.answer;field.value='';break}
    status.textContent=job.stage;
    await new Promise(resolve=>setTimeout(resolve,2200));
   }
  }catch(error){status.textContent=error.message}
  finally{button.disabled=false}
 });
}
