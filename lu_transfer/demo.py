"""Build a standalone, offline case study with untouched MOT17 JPEGs."""
from base64 import b64encode
import json
from pathlib import Path
import numpy as np
from zipfile import ZipFile

out = Path('lu_transfer')
root = Path('.work/lu')
seq = 'MOT17-11-DPM'
raw = np.loadtxt(root/'pred/base'/f'{seq}.txt',delimiter=',')
new = np.loadtxt(root/'pred/revbridge'/f'{seq}.txt',delimiter=',')
trace = json.loads((out/'trace.json').read_text())
with ZipFile('.work/MOT17Labels.zip') as z, z.open(f'train/{seq}/gt/gt.txt') as f:
    gt = np.loadtxt(f,delimiter=',')
    gt = gt[gt[:,1]==39]
assert all(d['motion']==0 and d['threshold']==.3 for d in trace.values())
images = ''
for frame,title in [(675,'Before the gap'),(704,'Fully occluded'),(730,'After the gap')]:
    jpg = b64encode((root/'frames/MOT17-11'/f'{frame:06d}.jpg').read_bytes()).decode()
    annotation = ''
    target, = gt[gt[:,0]==frame]
    if frame!=704:
        box, = raw[(raw[:,0]==frame)&(raw[:,1]==(34 if frame<700 else 41))]
        other, = new[(new[:,0]==frame)&(new[:,1]==34)]
        assert np.array_equal(box[2:6],other[2:6])
        x,y,w,h = box[2:6]
        a,b,c,d = target[2:6]
        overlap = (min(x+w,a+c)-max(x,a))*(min(y+h,b+d)-max(y,b))
        assert overlap/(w*h+c*d-overlap)>.8
        cls = 'bbox after' if frame>700 else 'bbox'
        annotation = f'<div class="{cls}" style="left:{x/19.2}%;top:{y/10.8}%;width:{w/19.2}%;height:{h/10.8}%"><b>ID 34</b></div>'
    else:
        assert target[8]==0
    images += f'<figure><div class="photo"><div class="orig"><img alt="Frame {frame} of MOT17-11" src="data:image/jpeg;base64,{jpg}">{annotation}</div></div><figcaption>{title} <span>Frame {frame}</span></figcaption></figure>'
rows = ''
for key,label in [('base','Lu et al.'),('revlocal','Lu + 2 paths'),('revbridge','Lu + 8 paths')]:
    v = trace[key]
    p = v['appearance']
    rows += f'<button data-id="{v["after"]}" aria-pressed="false"><strong>{label}</strong><div class="track"><i style="width:{p*200:.4f}%"></i></div><em>{p:.3f}</em><span>34 → {v["after"]}</span></button>'
html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One pedestrian, two tracking outcomes</title>
<style>
*{box-sizing:border-box}html{background:#11191e;color:#f4f5ef;font-family:-apple-system,BlinkMacSystemFont,Arial,sans-serif;font-variant-numeric:tabular-nums}
body{margin:0 auto;width:min(94vw,150vh,1490px);padding:3vh 0}header,footer,figcaption{display:flex;align-items:center;justify-content:space-between;gap:.5em}
header{font-size:clamp(11px,1.05vw,16px);color:#76e4bd;font-weight:600;letter-spacing:.09em;text-transform:uppercase}
h1{font-size:clamp(24px,min(3.25vw,5vh),50px);letter-spacing:-.035em;font-weight:600;margin:.48em 0 .34em}
p{color:#d1dce0;font-size:clamp(14px,min(1.37vw,2.2vh),22px);line-height:1.4;margin:0 0 1.15em}
section{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1vw}figure{margin:0}
.photo{position:relative;aspect-ratio:1.39;overflow:hidden;background:#273c44;border-radius:4px}
.orig{position:absolute;top:0;left:-24%;height:100%;aspect-ratio:16/9}img{width:100%;height:100%;display:block}
.bbox{position:absolute;border:3px solid var(--tone,#61ffba);box-shadow:0 0 0 1px #14222290}
.bbox b{position:absolute;background:var(--tone,#61ffba);color:#071711;right:100%;top:-3px;white-space:nowrap;padding:.23em .42em;font-size:clamp(12px,min(1.5vw,2.4vh),24px)}
figcaption{font-size:clamp(13px,min(1.32vw,2.2vh),21px);font-weight:600;margin-top:.52em}
figcaption span,footer{color:#acbdc5;font-size:clamp(11px,min(1.06vw,1.85vh),17px);font-weight:400}
button,.labels{display:grid;grid-template-columns:21% 1fr 12% 17%;gap:1%;align-items:center;text-align:left;padding:0 1.25%;width:100%}
.labels{margin:2.65vh 0 .7vh;color:#acbdc5;font-size:clamp(11px,min(1.02vw,1.7vh),16px)}
.labels div{position:relative}.labels b{position:absolute;left:60%;transform:translateX(-50%);white-space:nowrap;color:#ffce81;font-weight:500}
button{cursor:pointer;background:none;border:1px solid transparent;border-top-color:#34454d;color:inherit;font-family:inherit;font-size:clamp(13px,min(1.4vw,2.3vh),22px);height:clamp(38px,5.9vh,65px);font-variant-numeric:tabular-nums}
button span,.labels span{text-align:right}button em{text-align:right;font-style:normal}button strong{font-weight:500}
button[aria-pressed=true]{background:#1c3535;border-color:#64d7b2;border-radius:4px}button:hover{background:#243e42}
.track{position:relative;height:.59em;background:#30444d;border-radius:2px}.track i{display:block;height:100%;background:#adc2cd;border-radius:2px}
button:last-of-type i{background:#61e7b3}.track:after{content:'';position:absolute;width:2px;height:230%;background:#ffce81;left:60%;top:-65%}
footer{margin-top:1.9vh;line-height:1.35}a{color:inherit}footer span:last-child{white-space:nowrap}
@media(max-width:700px){section{grid-template-columns:1fr 1fr}figure:nth-child(2){display:none}button,.labels{grid-template-columns:28% 1fr 15% 21%}.labels div{color:transparent}.labels b{font-size:10px}footer{display:block}footer span{display:block;margin:8px 0}}
</style>
<header><span>AI in Math &nbsp; / &nbsp; Tracking after occlusion</span><span>MOT17-11 · DPM · train</span></header>
<h1>Can the tracker keep the same ID after 32 hidden frames?</h1>
<p>Pedestrian 39 disappears behind another person. Both trackers see the same boxes. They differ in how they link them.</p>
<section>IMAGES</section>
<div class="labels"><div>Tracker</div><div>Match score<b>Cutoff 0.300</b></div><span>Score</span><span>Track ID</span></div>
ROWS
<footer><span>The tracker decides at frame 722 using the last sighting at frame 687. The 8 paths use up to 4 future frames.<br>Selected example from <a href="https://motchallenge.net/data/MOT17/">MOT17</a> · <a href="https://github.com/amazon-science/path-consistency">Lu et al., CVPR 2024</a> · Ground-truth visibility is zero in frames 690–721.</span><span>Click a row or use ← →</span></footer>
<script>
const rows=Array.from(document.querySelectorAll("button"));let ix=2;
function show(i){ix=(i+3)%3;rows.forEach((r,j)=>r.setAttribute("aria-pressed",j===ix));const a=document.querySelector(".after");const id=rows[ix].dataset.id;a.style.setProperty("--tone",id==="34"?"#61ffba":"#ffab74");a.querySelector("b").textContent="ID "+id}
rows.forEach((r,j)=>r.onclick=()=>show(j));window.addEventListener("keydown",e=>{if(e.key==="ArrowRight"||e.key==="ArrowLeft"){e.preventDefault();show(ix+(e.key==="ArrowRight"?1:-1))}});show(2)
if(location.hash==="#figure"){
  document.querySelector("footer span:last-child").textContent="MOT17-11-DPM";
  document.body.style.width="min(94vw,160vh,1820px)";
  document.body.style.paddingTop="4vh";
}
</script></html>'''
(out/'Occlusion_Demo.html').write_text(html.replace('IMAGES',images).replace('ROWS',rows))
