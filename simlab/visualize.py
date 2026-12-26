"""Generate an offline, interactive visualization of actual released-model rollouts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from lab import Arm, Model, TASKS, camera, fk, observation, scene


def make_report(registry, output):
    registry = Path(registry)
    key = json.loads((registry/"active.json").read_text())["model"]
    checkpoint = registry/key/"checkpoint.npz"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != key:
        raise ValueError("Checkpoint failed integrity verification")
    model = Model(0)
    model.load(checkpoint)
    rng = np.random.default_rng(625)
    episodes = []
    for _ in range(4):
        targets, _ = scene(rng)
        for t in range(3):
            arm = Arm()
            action = model.predict(observation(camera(targets), t)[None])[0]
            frames = [arm.q.tolist()]
            for _ in range(60):
                point = arm.step(action)
                frames.append(arm.q.tolist())
            err = float(np.linalg.norm(point-targets[t]))
            episodes.append({"targets":targets.tolist(),"task":t,"frames":frames,"error":err,
                             "success":err<.1,"action":action.tolist()})
    template = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Robotics simulation replay</title>
<style>body{background:#101820;color:#e5efec;font:16px system-ui;margin:0;padding:24px}main{max-width:900px;margin:auto}h1{font-size:clamp(24px,5vw,36px)}p{color:#a7b9b9;line-height:1.55}.panel{background:#18272e;border:1px solid #30454c;border-radius:16px;padding:20px}canvas{width:100%;height:auto;background:#111b22;border-radius:12px}button,select{background:#243941;border:1px solid #496069;color:#fff;padding:10px;border-radius:8px;font:inherit}button{cursor:pointer}input{width:100%}.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:15px 0}.stats{display:flex;gap:20px;flex-wrap:wrap}.stats span{color:#78dbbf}small{color:#a7b9b9}</style>
<main><h1>Simulation policy replay</h1><p>Actual predicted joint setpoints from the trained model. The planar servo moves toward the selected colored target. This is a kinematic sandbox, not full humanoid physics.</p><div class="panel"><div class="controls"><label>Episode <select id="episode"></select></label><button id="play">Play</button><button id="reset">Reset</button></div><canvas id="view" width="720" height="580" aria-label="Planar robot arm and colored visual targets"></canvas><input id="frame" aria-label="Frame" type="range" min="0" max="60" value="0"><div class="stats"><div>Target <span id="task"></span></div><div>Current error <span id="err"></span></div><div>Final result <span id="result"></span></div><div>Frame <span id="count"></span></div></div></div><p><small>12 deterministic held-out illustration episodes. The full release evaluation is stored separately in the model registry.</small></p></main>
<script>const episodes=__DATA__, colors=['#ff7777','#71e39e','#73aaff'],names=['red','green','blue'];const sel=document.getElementById('episode'),scrub=document.getElementById('frame'),canvas=document.getElementById('view'),ctx=canvas.getContext('2d');let n=0,f=0,timer=null;episodes.forEach((e,i)=>{const o=document.createElement('option');o.value=i;o.textContent=(i+1)+' · reach '+names[e.task];sel.append(o)});const point=(x,y)=>[360+220*x,290-220*y];function line(a,b,c,w){ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.strokeStyle=c;ctx.lineWidth=w;ctx.lineCap='round';ctx.stroke()}function dot(p,r,c){ctx.beginPath();ctx.arc(...p,r,0,Math.PI*2);ctx.fillStyle=c;ctx.fill()}function draw(){const e=episodes[n],q=e.frames[f],el=[.6*Math.cos(q[0]),.6*Math.sin(q[0])],end=[el[0]+.45*Math.cos(q[0]+q[1]),el[1]+.45*Math.sin(q[0]+q[1])];ctx.clearRect(0,0,720,580);for(let j=-1;j<1.1;j+=.2){line(point(j,-1.2),point(j,1.2),'#25333a',1);line(point(-1.2,j),point(1.2,j),'#25333a',1)}e.targets.forEach((p,i)=>{const xy=point(...p);dot(xy,i===e.task?15:10,colors[i]);if(i===e.task){ctx.beginPath();ctx.arc(...xy,22,0,Math.PI*2);ctx.strokeStyle=colors[i];ctx.lineWidth=2;ctx.stroke()}});line(point(0,0),point(...el),'#83b9c9',15);line(point(...el),point(...end),'#a2d4d7',12);dot(point(0,0),13,'#e1ecec');dot(point(...el),9,'#d7e8e8');dot(point(...end),7,'#fff');document.getElementById('task').textContent=names[e.task];document.getElementById('err').textContent=(Math.hypot(end[0]-e.targets[e.task][0],end[1]-e.targets[e.task][1])*100).toFixed(1)+' cm';document.getElementById('result').textContent=e.success?'Success':'Miss';document.getElementById('count').textContent=f+'/60';scrub.value=f}function stop(){if(timer!==null)clearInterval(timer);timer=null;document.getElementById('play').textContent='Play'}sel.onchange=()=>{stop();n=Number(sel.value);f=0;draw()};scrub.oninput=()=>{stop();f=Number(scrub.value);draw()};document.getElementById('reset').onclick=()=>{stop();f=0;draw()};document.getElementById('play').onclick=()=>{if(timer!==null){stop();return}if(f===60)f=0;document.getElementById('play').textContent='Pause';timer=setInterval(()=>{f++;draw();if(f===60)stop()},50)};draw();</script></html>"""
    output = Path(output)
    output.write_text(template.replace("__DATA__",json.dumps(episodes,allow_nan=False)),encoding="utf-8")
    print(output.resolve())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry",required=True)
    p.add_argument("--out",default="simulation-replay.html")
    args=p.parse_args()
    make_report(args.registry,args.out)
