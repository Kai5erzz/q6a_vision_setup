import os
import time
from datetime import datetime

from flask import Flask, Response, jsonify, request


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:#E9E5DA}
::-webkit-scrollbar{width:9px;height:9px}
::-webkit-scrollbar-thumb{background:#CFC9BA;border-radius:6px}
::-webkit-scrollbar-track{background:transparent}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.18}}
</style>
</head>
<body>
<div style="height:100vh;display:flex;flex-direction:column;background:#E9E5DA;color:#20201D;font-family:'IBM Plex Sans',sans-serif;--accent:#BD5B3D;--accent-soft:rgba(189,91,61,0.12)">
<div style="position:fixed;inset:0;pointer-events:none;z-index:60;background-image:url(data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHdpZHRoPScyNDAnIGhlaWdodD0nMjQwJz48ZmlsdGVyIGlkPSduJz48ZmVUdXJidWxlbmNlIHR5cGU9J2ZyYWN0YWxOb2lzZScgYmFzZUZyZXF1ZW5jeT0nMC44NScgbnVtT2N0YXZlcz0nMicgc3RpdGNoVGlsZXM9J3N0aXRjaCcvPjxmZUNvbG9yTWF0cml4IHR5cGU9J3NhdHVyYXRlJyB2YWx1ZXM9JzAnLz48L2ZpbHRlcj48cmVjdCB3aWR0aD0nMTAwJScgaGVpZ2h0PScxMDAlJyBmaWx0ZXI9J3VybCgjbiknIG9wYWNpdHk9JzAuNTUnLz48L3N2Zz4=);opacity:0.5;mix-blend-mode:multiply"></div>

<header style="display:flex;align-items:flex-end;justify-content:space-between;padding:18px 26px 15px;border-bottom:1px solid #D6D0C1;background:#EEEAE1;box-shadow:0 1px 0 rgba(255,255,255,0.5)">
  <div>
    <div style="font-family:'IBM Plex Mono',monospace;font-size:10.5px;letter-spacing:.24em;color:#9A9486;text-transform:uppercase;margin-bottom:6px">Q6A &middot; Vision Debug Console</div>
    <h1 style="margin:0;font-family:'Newsreader',serif;font-weight:500;font-size:31px;letter-spacing:-.01em;color:#23211C;line-height:1">{title}</h1>
  </div>
  <div style="display:flex;align-items:center;gap:14px">
    <span id="engineBadge" style="font-family:'IBM Plex Mono',monospace;font-size:11px;letter-spacing:.04em;color:#5A574E;border:1px solid #D2CCBD;border-radius:5px;padding:6px 11px;background:#F6F4EE">QNN</span>
    <div style="display:flex;align-items:center;gap:8px">
      <span id="connDot" style="width:8px;height:8px;border-radius:50%;background:#9A9486;box-shadow:0 0 0 3px rgba(154,148,134,0.22)"></span>
      <span id="connText" style="font-family:'IBM Plex Mono',monospace;font-size:11px;letter-spacing:.12em;color:#3D3B34">CONNECTING</span>
      <span id="connSub" style="font-family:'IBM Plex Mono',monospace;font-size:11px;color:#9A9486"></span>
    </div>
  </div>
</header>

<div style="flex:1;display:flex;min-height:0">

  <section style="flex:1;min-width:0;display:flex;align-items:center;justify-content:center;padding:26px 28px;background:#E9E5DA">
    <div style="width:100%;max-width:980px;position:relative;aspect-ratio:16/9;border-radius:9px;overflow:hidden;background:#171511;border:1px solid #BFB8A8;box-shadow:0 1px 0 rgba(255,255,255,0.45), 0 20px 48px -18px rgba(38,28,14,0.46), 0 5px 14px rgba(38,28,14,0.16)">
      <div style="position:absolute;inset:0;background:radial-gradient(120% 92% at 50% 36%, #2A2620 0%, #171511 68%, #100E0B 100%)"></div>
      <div style="position:absolute;inset:0;background-image:radial-gradient(rgba(255,255,255,.05) 1px, transparent 1px);background-size:22px 22px;opacity:.5"></div>
      <div style="position:absolute;inset:0;background:repeating-linear-gradient(0deg, rgba(0,0,0,0) 0px, rgba(0,0,0,0) 2px, rgba(0,0,0,.12) 3px);opacity:.45;pointer-events:none"></div>
      <div style="position:absolute;inset:0;pointer-events:none;box-shadow:inset 0 0 0 1px rgba(255,255,255,0.07), inset 0 1px 16px rgba(255,255,255,0.05), inset 0 -52px 92px rgba(0,0,0,0.5), inset 0 28px 66px rgba(0,0,0,0.28)"></div>
      <img id="stream" src="/stream" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover">

      <div style="position:absolute;left:50%;top:50%;width:1px;height:28px;transform:translate(-50%,-50%);background:rgba(255,255,255,.32)"></div>
      <div style="position:absolute;left:50%;top:50%;width:28px;height:1px;transform:translate(-50%,-50%);background:rgba(255,255,255,.32)"></div>



      <div id="bboxOverlay" style="position:absolute;left:50%;top:50%;width:0;height:0;border:1.5px solid var(--accent,#BD5B3D);border-radius:2px;box-shadow:0 0 0 1px rgba(0,0,0,.35);display:none">
        <span id="bboxLabel" style="position:absolute;left:-1px;top:-19px;font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:.03em;color:#FBF8F2;background:var(--accent,#BD5B3D);padding:2px 6px;border-radius:2px;white-space:nowrap"></span>
      </div>

      <div style="position:absolute;left:13px;top:12px;display:flex;align-items:center;gap:7px;background:rgba(20,17,12,.55);padding:4px 9px;border-radius:5px;border:1px solid rgba(255,255,255,.13)">
        <span style="width:7px;height:7px;border-radius:50%;background:#E4533A;animation:blink 1.4s infinite"></span>
        <span style="font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:.2em;color:#F1ECE2">LIVE</span>
      </div>

      <div style="position:absolute;left:13px;right:13px;bottom:11px;display:flex;justify-content:space-between;font-family:'IBM Plex Mono',monospace;font-size:10.5px;letter-spacing:.05em;color:rgba(241,236,226,.8)">
        <span id="vInfo1">- &middot; -</span>
        <span id="vInfo2">- &middot; -</span>
      </div>
    </div>
  </section>

  <aside style="width:360px;flex:none;border-left:1px solid #DCD7CB;background:#EFEBE1;box-shadow:inset 1px 0 0 rgba(255,255,255,0.4);overflow-y:auto;padding:18px 18px 26px;display:flex;flex-direction:column;gap:13px" id="sidebar">
  </aside>
</div>

<footer style="display:flex;justify-content:space-between;align-items:center;padding:11px 26px;border-top:1px solid #D6D0C1;background:#EEEAE1;box-shadow:inset 0 1px 0 rgba(255,255,255,0.5);font-family:'IBM Plex Mono',monospace;font-size:10px;letter-spacing:.06em;color:#928C7E">
  <span>Q6A Vision Framework</span>
  <span id="footerMeta">radxa-dragon-q6a</span>
</footer>
</div>

<script>
const API="/api/status",LOGS="/api/logs",SNAP="/api/snapshot",CFG="/api/config";
let configSchema=[],logsData=[];
function f(n,k){return Number(n).toFixed(k)}
function sgn(n,k){return(n>=0?'+':'\u2212')+Math.abs(n).toFixed(k)}
function el(tag,attrs,children){const e=document.createElement(tag);if(attrs)Object.entries(attrs).forEach(([k,v])=>{if(k==='style'&&typeof v==='object')Object.assign(e.style,v);else if(k.startsWith('on'))e.addEventListener(k.slice(2).toLowerCase(),v);else e.setAttribute(k,v)});if(children)children.forEach(c=>{if(typeof c==='string')e.appendChild(document.createTextNode(c));else if(c)e.appendChild(c)});return e}

function card(title,id,rows){
  const d=el('div',{style:{background:'#FBFAF7',border:'1px solid #E1DCCE',borderTopColor:'#F0ECE1',borderRadius:'8px',padding:'14px 15px',boxShadow:'inset 0 1px 0 rgba(255,255,255,0.7), 0 1px 2px rgba(60,48,28,0.05), 0 10px 22px -14px rgba(60,48,28,0.30)'}});
  const hdr=el('div',{style:{display:'flex',alignItems:'center',justifyContent:'space-between',paddingBottom:'8px',marginBottom:'8px',borderBottom:'1px solid #EBE7DC'}},[
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'10.5px',letterSpacing:'.16em',textTransform:'uppercase',color:'#46443D',fontWeight:'600',paddingLeft:'10px',borderLeft:'2px solid var(--accent,#BD5B3D)',lineHeight:'1.05'}},[title]),
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'9.5px',color:'#B3AD9E'}},[id])
  ]);
  d.appendChild(hdr);
  rows.forEach(r=>{
    d.appendChild(el('div',{style:{display:'flex',alignItems:'baseline',justifyContent:'space-between',gap:'12px',padding:'3.5px 0'}},[
      el('span',{style:{fontFamily:"'IBM Plex Sans',sans-serif",fontSize:'12px',color:'#736F64'}},[r.k]),
      el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'12px',color:'#2A271F',fontWeight:'500',textAlign:'right'}},[String(r.v)])
    ]));
  });
  return d;
}

function latCard(g2g,pre,inf,post,ser){
  const d=el('div',{style:{background:'#FBFAF7',border:'1px solid #E1DCCE',borderTopColor:'#F0ECE1',borderRadius:'8px',padding:'14px 15px',boxShadow:'inset 0 1px 0 rgba(255,255,255,0.7), 0 1px 2px rgba(60,48,28,0.05), 0 10px 22px -14px rgba(60,48,28,0.30)'}});
  d.appendChild(el('div',{style:{display:'flex',alignItems:'center',justifyContent:'space-between',paddingBottom:'8px',marginBottom:'11px',borderBottom:'1px solid #EBE7DC'}},[
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'10.5px',letterSpacing:'.16em',textTransform:'uppercase',color:'#46443D',fontWeight:'600',paddingLeft:'10px',borderLeft:'2px solid var(--accent,#BD5B3D)',lineHeight:'1.05'}},['Latency']),
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'9.5px',color:'#B3AD9E'}},['03'])
  ]));
  const boxes=el('div',{style:{display:'flex',gap:'10px',marginBottom:'13px'}});
  [['g2g \u00b7 P50',g2g.p50],['g2g \u00b7 P99',g2g.p99]].forEach(([lbl,val])=>{
    const bx=el('div',{style:{flex:'1',background:'#F1EDE3',border:'1px solid #E4DFD2',borderTopColor:'#D9D3C5',borderRadius:'6px',padding:'9px 11px',boxShadow:'inset 0 1px 2px rgba(90,70,40,0.09)'}},[
      el('div',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'9px',letterSpacing:'.1em',textTransform:'uppercase',color:'#938D7E',marginBottom:'3px'}},[lbl]),
      el('div',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'19px',color:'#2A271F',lineHeight:'1'}},[f(val||0,1),el('span',{style:{fontSize:'10px',color:'#938D7E',marginLeft:'2px'}},['ms'])])
    ]);
    boxes.appendChild(bx);
  });
  d.appendChild(boxes);
  const segs=[{l:'preprocess',ms:pre.p50||0,c:'#C79A3E'},{l:'infer',ms:inf.p50||0,c:'#B5512F'},{l:'postprocess',ms:post.p50||0,c:'#6E8C66'},{l:'serial',ms:ser.p50||0,c:'#5E7C92'}];
  const tot=segs.reduce((a,b)=>a+b.ms,0)||1;
  const bar=el('div',{style:{display:'flex',height:'13px',borderRadius:'4px',overflow:'hidden',background:'#EAE4D6',border:'1px solid #DDD7C8',boxShadow:'inset 0 1px 2px rgba(80,60,30,0.14)'}});
  segs.forEach(s=>{bar.appendChild(el('div',{style:{height:'100%',width:(s.ms/tot*100)+'%',backgroundColor:s.c,backgroundImage:'linear-gradient(180deg, rgba(255,255,255,0.26), rgba(0,0,0,0.13))',boxShadow:'inset -1px 0 0 rgba(0,0,0,0.08)'}}))});
  d.appendChild(bar);
  const legend=el('div',{style:{display:'grid',gridTemplateColumns:'1fr 1fr',gap:'6px 14px',marginTop:'12px'}});
  segs.forEach(s=>{
    legend.appendChild(el('div',{style:{display:'flex',alignItems:'center',gap:'7px'}},[
      el('span',{style:{width:'9px',height:'9px',borderRadius:'2px',background:s.c,flex:'none'}}),
      el('span',{style:{fontFamily:"'IBM Plex Sans',sans-serif",fontSize:'11px',color:'#736F64',flex:'1'}},[s.l]),
      el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'11px',color:'#3A372F'}},[f(s.ms,1)+' ms'])
    ]));
  });
  d.appendChild(legend);
  return d;
}

function paramCard(){
  const d=el('div',{id:'paramCard',style:{background:'#FBFAF7',border:'1px solid #E1DCCE',borderTopColor:'#F0ECE1',borderRadius:'8px',padding:'14px 15px',boxShadow:'inset 0 1px 0 rgba(255,255,255,0.7), 0 1px 2px rgba(60,48,28,0.05), 0 10px 22px -14px rgba(60,48,28,0.30)',display:'none'}});
  d.appendChild(el('div',{style:{display:'flex',alignItems:'center',justifyContent:'space-between',paddingBottom:'8px',marginBottom:'11px',borderBottom:'1px solid #EBE7DC'}},[
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'10.5px',letterSpacing:'.16em',textTransform:'uppercase',color:'#46443D',fontWeight:'600',paddingLeft:'10px',borderLeft:'2px solid var(--accent,#BD5B3D)',lineHeight:'1.05'}},['Parameters']),
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'9.5px',color:'#B3AD9E'}},['07'])
  ]));
  d.appendChild(el('div',{id:'paramSliders'}));
  const btns=el('div',{style:{display:'flex',gap:'8px',marginTop:'4px'}},[
    el('button',{id:'applyBtn',onClick:applyConfig,style:{flex:'1',fontFamily:"'IBM Plex Mono',monospace",fontSize:'11px',letterSpacing:'.08em',textTransform:'uppercase',padding:'8px 10px',borderRadius:'5px',border:'1px solid var(--accent,#BD5B3D)',background:'var(--accent,#BD5B3D)',color:'#FBF8F2',cursor:'pointer'}},['Apply']),
    el('button',{onClick:resetConfig,style:{flex:'1',fontFamily:"'IBM Plex Mono',monospace",fontSize:'11px',letterSpacing:'.08em',textTransform:'uppercase',padding:'8px 10px',borderRadius:'5px',border:'1px solid #D0CABB',background:'#F6F4EE',color:'#4A4840',cursor:'pointer'}},['Reset'])
  ]);
  d.appendChild(btns);
  return d;
}

function actionsCard(){
  const d=el('div',{style:{background:'#FBFAF7',border:'1px solid #E1DCCE',borderTopColor:'#F0ECE1',borderRadius:'8px',padding:'14px 15px',boxShadow:'inset 0 1px 0 rgba(255,255,255,0.7), 0 1px 2px rgba(60,48,28,0.05), 0 10px 22px -14px rgba(60,48,28,0.30)'}});
  d.appendChild(el('div',{style:{display:'flex',alignItems:'center',justifyContent:'space-between',paddingBottom:'8px',marginBottom:'11px',borderBottom:'1px solid #EBE7DC'}},[
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'10.5px',letterSpacing:'.16em',textTransform:'uppercase',color:'#46443D',fontWeight:'600',paddingLeft:'10px',borderLeft:'2px solid var(--accent,#BD5B3D)',lineHeight:'1.05'}},['Actions']),
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'9.5px',color:'#B3AD9E'}},['08'])
  ]));
  const btns=el('div',{style:{display:'flex',gap:'8px'}},[
    el('button',{onClick:doSnapshot,style:{flex:'1',fontFamily:"'IBM Plex Mono',monospace",fontSize:'11px',letterSpacing:'.08em',textTransform:'uppercase',padding:'9px 10px',borderRadius:'5px',border:'1px solid #D0CABB',background:'#F6F4EE',color:'#4A4840',cursor:'pointer'}},['Snapshot']),
    el('button',{onClick:refreshLogs,style:{flex:'1',fontFamily:"'IBM Plex Mono',monospace",fontSize:'11px',letterSpacing:'.08em',textTransform:'uppercase',padding:'9px 10px',borderRadius:'5px',border:'1px solid #D0CABB',background:'#F6F4EE',color:'#4A4840',cursor:'pointer'}},['Refresh'])
  ]);
  d.appendChild(btns);
  return d;
}

function logsCard(){
  const d=el('div',{style:{background:'#FBFAF7',border:'1px solid #E1DCCE',borderTopColor:'#F0ECE1',borderRadius:'8px',padding:'14px 15px',boxShadow:'inset 0 1px 0 rgba(255,255,255,0.7), 0 1px 2px rgba(60,48,28,0.05), 0 10px 22px -14px rgba(60,48,28,0.30)'}});
  const hdr=el('div',{style:{display:'flex',alignItems:'center',justifyContent:'space-between',paddingBottom:'8px',marginBottom:'10px',borderBottom:'1px solid #EBE7DC'}},[
    el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'10.5px',letterSpacing:'.16em',textTransform:'uppercase',color:'#46443D',fontWeight:'600',paddingLeft:'10px',borderLeft:'2px solid var(--accent,#BD5B3D)',lineHeight:'1.05'}},['Logs']),
    el('span',{id:'logCount',style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'9.5px',color:'#B3AD9E'}},['0 / 200'])
  ]);
  d.appendChild(hdr);
  d.appendChild(el('div',{id:'logBox',style:{backgroundColor:'#16140F',backgroundImage:'radial-gradient(130% 120% at 50% 0%, rgba(255,255,255,0.045), transparent 62%)',border:'1px solid #322D23',borderRadius:'6px',padding:'10px 11px',maxHeight:'160px',overflowY:'auto',boxShadow:'inset 0 2px 7px rgba(0,0,0,0.5)',fontFamily:"'IBM Plex Mono',monospace",fontSize:'10.5px',lineHeight:'1.7'}}));
  return d;
}

function lvlColor(l){return{INFO:'#8C8675',OK:'#6E8C66',WARN:'#C79A3E',ERR:'#C25A3C'}[l]||'#8C8675'}

function buildSidebar(){
  const sb=document.getElementById('sidebar');
  sb.innerHTML='';
  sb.appendChild(card('Camera','01',[
    {k:'device',v:'-'},
    {k:'resolution',v:'-'},
    {k:'fps',v:'-'},
    {k:'backend',v:'-'}
  ]));
  sb.appendChild(card('Detector','02',[
    {k:'engine',v:'-'},
    {k:'infer_ms',v:'-'},
    {k:'detect_fps',v:'-'},
    {k:'detections',v:'-'},
    {k:'class',v:'-'}
  ]));
  sb.appendChild(latCard({p50:0},{p50:0},{p50:0},{p50:0},{p50:0}));
  sb.appendChild(card('Target','04',[
    {k:'cx',v:'-'},{k:'cy',v:'-'},{k:'err_x',v:'-'},{k:'err_y',v:'-'},{k:'confidence',v:'-'},{k:'status',v:'-'}
  ]));
  sb.appendChild(card('Performance','05',[
    {k:'capture_fps',v:'-'},{k:'stream_fps',v:'-'},{k:'jpeg_ms',v:'-'},{k:'skipped',v:'-'},{k:'clients',v:'-'}
  ]));
  sb.appendChild(card('Serial','06',[
    {k:'port',v:'-'},{k:'ok',v:'-'}
  ]));
  sb.appendChild(paramCard());
  sb.appendChild(actionsCard());
  sb.appendChild(logsCard());
}

function updateSidebar(d){
  const cam=d.camera||{},tgt=d.target||{},p=d.perf||{},ser=d.serial||{},pr=d.preview||{},lat=d.latency||{},g2g=lat.glass_to_glass||{},pre=lat.preprocess||{},inf=lat.infer||{},post=lat.postprocess||{},srl=lat.serial||{};
  const cards=document.querySelectorAll('#sidebar > div');
  if(cards[0]){
    const rows=cards[0].querySelectorAll('span[style*="text-align"]');
    if(rows[0])rows[0].textContent=cam.device||'-';
    if(rows[1])rows[1].textContent=cam.resolution||'-';
    if(rows[2])rows[2].textContent=cam.actual_fps||'-';
    if(rows[3])rows[3].textContent=cam.backend||'-';
  }
  if(cards[1]){
    const rows=cards[1].querySelectorAll('span[style*="text-align"]');
    if(rows[0])rows[0].textContent=d.engine||'-';
    if(rows[1])rows[1].textContent=p.infer_ms!=null?f(p.infer_ms,1):'-';
    if(rows[2])rows[2].textContent=p.detect_fps!=null?f(p.detect_fps,1):'-';
    if(rows[3])rows[3].textContent=p.detection_count!=null?p.detection_count:'-';
    if(rows[4])rows[4].textContent=tgt.class_name||'-';
  }
  if(cards[2]){
    cards[2].parentNode.replaceChild(latCard(g2g,pre,inf,post,srl),cards[2]);
  }
  if(cards[3]){
    const rows=cards[3].querySelectorAll('span[style*="text-align"]');
    if(rows[0])rows[0].textContent=tgt.cx!=null?f(tgt.cx,1):'-';
    if(rows[1])rows[1].textContent=tgt.cy!=null?f(tgt.cy,1):'-';
    if(rows[2])rows[2].textContent=tgt.err_x!=null?sgn(tgt.err_x,1):'-';
    if(rows[3])rows[3].textContent=tgt.err_y!=null?sgn(tgt.err_y,1):'-';
    if(rows[4])rows[4].textContent=tgt.confidence!=null?f(tgt.confidence,2):'-';
    if(rows[5]){
      rows[5].textContent=tgt.status||'-';
      rows[5].style.color=tgt.status==='OK'?'#6E8C66':'#C25A3C';
    }
  }
  if(cards[4]){
    const rows=cards[4].querySelectorAll('span[style*="text-align"]');
    if(rows[0])rows[0].textContent=p.capture_fps!=null?f(p.capture_fps,1):'-';
    if(rows[1])rows[1].textContent=p.stream_fps!=null?f(p.stream_fps,1):'-';
    if(rows[2])rows[2].textContent=p.jpeg_ms!=null?f(p.jpeg_ms,1):'-';
    if(rows[3])rows[3].textContent=p.frames_skipped!=null?p.frames_skipped:'-';
    if(rows[4])rows[4].textContent=pr.client_count!=null?pr.client_count:'-';
  }
  if(cards[5]){
    const rows=cards[5].querySelectorAll('span[style*="text-align"]');
    if(rows[0])rows[0].textContent=ser.serial_port||'none';
    if(rows[1]){
      rows[1].textContent=ser.serial_ok?'true':'false';
      rows[1].style.color=ser.serial_ok?'#6E8C66':'#C25A3C';
    }
  }
  document.getElementById('engineBadge').textContent=d.engine||'QNN';
  const connOk=true;
  const dot=document.getElementById('connDot');
  dot.style.background=connOk?'#6E8C66':'#C25A3C';
  dot.style.boxShadow=connOk?'0 0 0 3px rgba(110,140,102,0.22)':'0 0 0 3px rgba(194,90,60,0.22)';
  document.getElementById('connText').textContent='CONNECTED';
  document.getElementById('connSub').textContent='\u00b7 '+f(p.stream_fps||0,0)+' fps';
  const cxv=tgt.cx||0,cyv=tgt.cy||0;
  const cxn=cxv/(pr.width||1280),cyn=cyv/(pr.height||720);

  const bbox=document.getElementById('bboxOverlay');
  if(tgt.bbox){
    const[bx1,by1,bx2,by2]=tgt.bbox;
    const bw=pr.width||1280,bh=pr.height||720;
    bbox.style.display='';
    bbox.style.left=(bx1/bw*100)+'%';
    bbox.style.top=(by1/bh*100)+'%';
    bbox.style.width=((bx2-bx1)/bw*100)+'%';
    bbox.style.height=((by2-by1)/bh*100)+'%';
    document.getElementById('bboxLabel').textContent=(tgt.class_name||'target')+' '+f(tgt.confidence||0,2);
  }else{bbox.style.display='none';}
  document.getElementById('vInfo1').textContent=(cam.resolution||'-')+' \u00b7 '+f(p.capture_fps||0,1)+' fps';
  document.getElementById('vInfo2').textContent='infer '+f(p.infer_ms||0,1)+' ms \u00b7 '+(d.engine||'QNN');
  document.getElementById('footerMeta').textContent='radxa-dragon-q6a \u00b7 uptime '+(d.uptime_s!=null?Math.floor(d.uptime_s)+'s':'-');
}

function renderLogs(logs){
  const box=document.getElementById('logBox');
  box.innerHTML='';
  (logs||[]).forEach(l=>{
    const parts=l.match(/^\[(\d{2}:\d{2}:\d{2})\]\s*(.*)$/);
    const time=parts?parts[1]:'--:--:--';
    const msg=parts?parts[2]:l;
    let level='INFO',color='#8C8675';
    if(msg.includes('[WARN]')||msg.includes('THERMAL')){level='WARN';color='#C79A3E';}
    else if(msg.includes('[ERROR]')||msg.includes('ERROR')){level='ERR';color='#C25A3C';}
    else if(msg.includes('[OK]')||msg.includes('OK')||msg.includes('ready')){level='OK';color='#6E8C66';}
    const row=el('div',{style:{display:'flex',gap:'8px'}},[
      el('span',{style:{color:'#6B6555',flex:'none'}},[time]),
      el('span',{style:{color:color,flex:'none',width:'36px'}},[level]),
      el('span',{style:{color:'#C8C2B2',whiteSpace:'pre-wrap',wordBreak:'break-word'}},[msg])
    ]);
    box.appendChild(row);
  });
  box.scrollTop=99999;
  document.getElementById('logCount').textContent=(logs?logs.length:0)+' / 200';
}

function poll(){
  fetch(API).then(r=>r.json()).then(d=>{
    updateSidebar(d);
  }).catch(()=>{
    document.getElementById('connText').textContent='DISCONNECTED';
    document.getElementById('connDot').style.background='#C25A3C';
  });
}
function refreshLogs(){
  fetch(LOGS).then(r=>r.json()).then(d=>{renderLogs(d.logs);});
}
function doSnapshot(){
  fetch(SNAP,{method:'POST'}).then(r=>r.json()).then(d=>{
    refreshLogs();
  });
}
function loadConfig(){
  fetch(CFG).then(r=>r.json()).then(d=>{
    if(!d.params||d.params.length===0)return;
    configSchema=d.params;
    document.getElementById('paramCard').style.display='';
    const box=document.getElementById('paramSliders');
    box.innerHTML='';
    d.params.forEach((p,i)=>{
      if(p.kind==='float'||p.kind==='int'){
        const row=el('div',{style:{marginBottom:'12px'}});
        const hdr=el('div',{style:{display:'flex',justifyContent:'space-between',alignItems:'baseline',marginBottom:'6px'}},[
          el('span',{style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'11.5px',color:'#4A4840'}},[p.label||p.key]),
          el('span',{id:'sv_'+p.key,style:{fontFamily:"'IBM Plex Mono',monospace",fontSize:'11.5px',color:'#2A271F'}},[String(p.value)])
        ]);
        row.appendChild(hdr);
        const inp=el('input',{type:'range',min:String(p.min),max:String(p.max),step:String(p.step),value:String(p.value),style:{width:'100%',height:'4px',accentColor:'var(--accent,#BD5B3D)'}});
        inp.addEventListener('input',function(){document.getElementById('sv_'+p.key).textContent=p.kind==='int'?this.value:parseFloat(this.value).toFixed(2)});
        row.appendChild(inp);
        box.appendChild(row);
      }
    });
  }).catch(()=>{});
}
function applyConfig(){
  const updates={};
  configSchema.forEach(p=>{
    const el=document.querySelector('#paramSliders input[type=range]');
    if(!el)return;
    configSchema.forEach((pp,i)=>{
      const inp=document.querySelectorAll('#paramSliders input[type=range]')[i];
      if(inp)updates[pp.key]=pp.kind==='int'?parseInt(inp.value):parseFloat(inp.value);
    });
  });
  fetch(CFG,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(updates)}).then(r=>r.json()).then(d=>{refreshLogs();});
}
function resetConfig(){loadConfig();}

buildSidebar();
poll();
refreshLogs();
loadConfig();
setInterval(poll,500);
setInterval(refreshLogs,3000);
setInterval(loadConfig,10000);
</script>
</body>
</html>"""




def create_dashboard_app(stream, get_status=None, get_config=None,
                         set_config=None, title="Q6A Vision"):
    app = Flask(__name__)
    start = time.monotonic()
    logs = []

    def log(msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        logs.append(line)
        del logs[:-200]

    log(f"{title} started")

    @app.route("/")
    def index():
        return HTML_TEMPLATE.replace("{title}", title)

    @app.route("/stream")
    @app.route("/video_feed")
    def video_feed():
        return Response(stream.generate(),
                        mimetype="multipart/x-mixed-replace; boundary=frame",
                        headers={
                            "Cache-Control": "no-cache,no-store,must-revalidate",
                            "Pragma": "no-cache",
                            "Expires": "0",
                            "X-Accel-Buffering": "no",
                        })

    @app.route("/api/status")
    def status():
        data = {"uptime_s": round(time.monotonic() - start, 1)}
        if get_status:
            data.update(get_status())
        data.setdefault("camera", {})
        data.setdefault("target", {})
        data.setdefault("perf", {})
        data.setdefault("serial", {})
        data.setdefault("preview", {})
        data["preview"].setdefault("client_count", getattr(stream, "client_count", 0))
        return jsonify(data)

    @app.route("/api/logs")
    def api_logs():
        return jsonify({"logs": logs})

    @app.route("/api/snapshot", methods=["POST", "GET"])
    def api_snapshot():
        frame = stream.latest_frame_bgr()
        if frame is None:
            return jsonify({"ok": False, "message": "No frame"})
        import cv2
        snap_dir = os.path.expanduser("~/q6a_vision_setup/logs/web_snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        path = os.path.join(snap_dir, datetime.now().strftime("q6a_%Y%m%d_%H%M%S.jpg"))
        ok = cv2.imwrite(path, frame)
        msg = path if ok else "Save failed"
        log(f"snapshot: {msg}")
        return jsonify({"ok": bool(ok), "message": msg})

    @app.route("/api/config", methods=["GET", "POST"])
    def api_config():
        if request.method == "GET":
            cfg = get_config() if get_config else {}
            # If get_config returns a ConfigManager, use its schema
            if hasattr(cfg, "schema"):
                return jsonify({"params": cfg.schema(), "values": cfg.values()})
            return jsonify(cfg)
        if not set_config:
            return jsonify({"error": "config not supported"}), 400
        data = request.get_json(force=True)
        # If set_config returns results, format them
        result = set_config(data)
        if isinstance(result, list):
            msgs = [m for ok, m in result if ok]
            errs = [m for ok, m in result if not ok]
            log(f"config: {len(msgs)} updated, {len(errs)} errors")
            return jsonify({"ok": len(errs) == 0,
                           "message": "; ".join(msgs[:5]),
                           "errors": errs})
        log("config updated")
        return jsonify({"ok": True, "message": "updated"})

    app.log_msg = log
    return app
