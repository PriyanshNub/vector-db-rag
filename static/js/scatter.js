// ════════════════════════════════════════════════════════════
//  SCATTER PLOT
// ════════════════════════════════════════════════════════════
const sc=document.getElementById('scatter'), ctx=sc.getContext('2d');
let bounds={minX:-1,maxX:1,minY:-1,maxY:1};

function resize() { const r=sc.parentElement.getBoundingClientRect(); sc.width=r.width; sc.height=r.height; }
window.addEventListener('resize', resize);

function w2c(wx,wy) {
  const P=70,W=sc.width,H=sc.height,rx=bounds.maxX-bounds.minX||1,ry=bounds.maxY-bounds.minY||1;
  return [P+((wx-bounds.minX)/rx)*(W-2*P), H-P-((wy-bounds.minY)/ry)*(H-2*P)];
}

function drawFrame() {
  ctx.clearRect(0,0,sc.width,sc.height);
  ctx.fillStyle='#07070f'; ctx.fillRect(0,0,sc.width,sc.height);
  ctx.strokeStyle='#0e0e1e'; ctx.lineWidth=1;
  for (let i=0;i<=8;i++) {
    const tx=70+(i/8)*(sc.width-140),ty=70+(i/8)*(sc.height-140);
    ctx.beginPath();ctx.moveTo(tx,70);ctx.lineTo(tx,sc.height-70);ctx.stroke();
    ctx.beginPath();ctx.moveTo(70,ty);ctx.lineTo(sc.width-70,ty);ctx.stroke();
  }
  ctx.fillStyle='#1a1a38'; ctx.font='11px Fira Code,monospace';
  ctx.fillText('PC₁ →',sc.width/2-40,sc.height-18);
  ctx.save();ctx.translate(18,sc.height/2+50);ctx.rotate(-Math.PI/2);ctx.fillText('PC₂ →',0,0);ctx.restore();
  ctx.fillStyle='#151530'; ctx.font='12px Fira Code,monospace';
  ctx.fillText('2D PCA Projection  ·  Semantic Space',80,28);

  if (queryPt && hitIds.size>0) {
    const [qx,qy]=w2c(queryPt.x,queryPt.y);
    for (const pt of pcaPoints) {
      if (!hitIds.has(pt.item.id)) continue;
      const [px,py]=w2c(pt.x,pt.y);
      ctx.strokeStyle='rgba(108,99,255,0.18)'; ctx.lineWidth=1; ctx.setLineDash([4,4]);
      ctx.beginPath();ctx.moveTo(qx,qy);ctx.lineTo(px,py);ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  for (const pt of pcaPoints) {
    const [cx,cy]=w2c(pt.x,pt.y);
    const col=COL[pt.item.category]||COL.default;
    const isHit=hitIds.has(pt.item.id), r=isHit?10:7;
    if (isHit) {
      const pr=r+7+Math.sin(pulse)*3.5;
      ctx.beginPath();ctx.arc(cx,cy,pr,0,2*Math.PI);
      ctx.strokeStyle=col+'55';ctx.lineWidth=1.5;ctx.stroke();
    }
    const grd=ctx.createRadialGradient(cx,cy,0,cx,cy,r*3);
    grd.addColorStop(0,col+(isHit?'bb':'88'));grd.addColorStop(1,'transparent');
    ctx.beginPath();ctx.arc(cx,cy,r*3,0,2*Math.PI);ctx.fillStyle=grd;ctx.fill();
    ctx.beginPath();ctx.arc(cx,cy,r,0,2*Math.PI);ctx.fillStyle=col;ctx.fill();
    if (hoverItem&&hoverItem.id===pt.item.id) {
      ctx.beginPath();ctx.arc(cx,cy,r+5,0,2*Math.PI);ctx.strokeStyle=col;ctx.lineWidth=1.5;ctx.stroke();
    }
  }
  if (queryPt) {
    const [qx,qy]=w2c(queryPt.x,queryPt.y);
    ctx.save();ctx.translate(qx,qy);
    ctx.shadowColor='#fff';ctx.shadowBlur=18;
    ctx.beginPath();
    for (let i=0;i<10;i++){const a=(i*Math.PI/5)-Math.PI/2,rr=i%2===0?13:5;if(i===0)ctx.moveTo(Math.cos(a)*rr,Math.sin(a)*rr);else ctx.lineTo(Math.cos(a)*rr,Math.sin(a)*rr);}
    ctx.closePath();ctx.fillStyle='#fff';ctx.fill();
    ctx.shadowBlur=0;ctx.restore();
    ctx.fillStyle='#aaaacc';ctx.font='10px Fira Code,monospace';ctx.fillText('query',qx+16,qy+4);
  }
  if (!pcaPoints.length) {
    ctx.fillStyle='#1a1a38';ctx.font='13px Fira Code,monospace';ctx.textAlign='center';
    ctx.fillText('Connecting to VectorDB…',sc.width/2,sc.height/2);ctx.textAlign='left';
  }
  pulse+=0.05;
  requestAnimationFrame(drawFrame);
}

sc.addEventListener('mousemove', e => {
  const rect=sc.getBoundingClientRect(),mx=e.clientX-rect.left,my=e.clientY-rect.top;
  hoverItem=null; let best=18;
  for (const pt of pcaPoints) {
    const [cx,cy]=w2c(pt.x,pt.y),d=Math.hypot(mx-cx,my-cy);
    if (d<best){best=d;hoverItem=pt.item;}
  }
  const tip=document.getElementById('tip');
  if (hoverItem) {
    const col=COL[hoverItem.category]||COL.default;
    tip.style.display='block';tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY-8)+'px';
    tip.innerHTML=`<span style="color:${col}">[${esc(hoverItem.category)}]</span><br>${esc(hoverItem.metadata)}`;
  } else tip.style.display='none';
});
sc.addEventListener('mouseleave',()=>{hoverItem=null;document.getElementById('tip').style.display='none';});
