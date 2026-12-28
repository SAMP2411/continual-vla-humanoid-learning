"""Export an offline, scrubbable replay from MuJoCo camera frames."""

import argparse
import base64
import io
import json
from pathlib import Path

import push
from PIL import Image

PAGE = """<!doctype html><meta charset=utf-8><title>SimLab | Contact and balance</title>
<meta name=viewport content="width=device-width, initial-scale=1">
<style>
body{background:#101820;color:#eff7fa;font:17px system-ui;margin:4vh auto;width:min(94%,880px)}
small,output{color:#69decb;letter-spacing:.08em}h1{margin:.3em 0;font-size:clamp(23px,4vw,36px)}
img,input{width:100%;accent-color:#69decb}img{border-radius:12px}
button{border:none;background:#69decb;color:#132432;font:bold 16px system-ui;
border-radius:8px;padding:.6em 1em;margin:10px 12px 0 0}output{display:inline-block}
p{color:#bfccd5;line-height:1.55}</style>
<small>SIMLAB &nbsp; / &nbsp; MUJOCO &nbsp; / &nbsp; 03</small>
<h1>Can the robot push without falling?</h1>
<p>Watch the right arm touch the orange block. The rail allows horizontal movement only.
Compare both trials from the same 28 cm starting position.</p>
<img id=frame alt="Standing robot beside a sliding block">
<input id=timeline type=range min=0 max=59 value=0 aria-label="Simulation frame">
<button id=play>Play</button><button id=mode>Show idle arm</button><output id=stats></output>
<p>Pause at first contact. The arm is already moving, but the block only starts moving
once the arm reaches it. The shoulder follows a fixed schedule with no camera feedback.</p>
<script>
const runs=DATA;
let trial=0,i=0,timer;
function show(){
 const [img,t,cm,contact]=runs[trial][i];
 frame.src='data:image/jpeg;base64,'+img; timeline.value=i;
 stats.textContent=t.toFixed(2)+' s   /   '+cm.toFixed(1)+' cm moved   /   '+
 (contact?'Contact observed':'No contact yet');
}
function stop(){clearInterval(timer);timer=null;play.textContent='Play'}
play.onclick=()=>{if(timer)return stop();if(i===59)i=0;show();play.textContent='Pause';
timer=setInterval(()=>{i++;show();if(i===59)stop()},40)}
timeline.oninput=()=>{stop();i=+timeline.value;show()}
mode.onclick=()=>{trial=1-trial;mode.textContent=trial?'Show push':'Show idle arm';show()}
show()
</script>"""


def render(path):
    mj = push.mj
    model = mj.MjModel.from_xml_string(push.scene())
    model.vis.headlight.ambient[:] = .55
    model.vis.headlight.diffuse[:] = .85
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = (0.15, 0, 0.87)
    camera.distance, camera.azimuth, camera.elevation = 2.45, 114, -9
    runs = []
    with mj.Renderer(model, 400, 640) as renderer:

        def sample(data, contact):
            renderer.update_scene(data, camera=camera)
            stream = io.BytesIO()
            Image.fromarray(renderer.render()).save(stream, "JPEG", quality=86)
            encoded = base64.b64encode(stream.getvalue()).decode()
            runs[-1].append(
                [encoded, data.time, 100 * (data.joint("rail").qpos[0] - 0.28), contact]
            )

        for angle in (0.85, 0):
            runs.append([])
            print(push.trial(model, 0.28, angle, sample))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.replace("DATA", json.dumps(runs)), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
