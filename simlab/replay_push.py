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
<small>SIMLAB &nbsp; / &nbsp; MUJOCO &nbsp; / &nbsp; LESSON</small>
<h1>QUESTION</h1>
<p>Compare both trials from a START cm starting position.
The orange block moves on a horizontal rail.</p>
<img id=frame alt="Standing robot beside a sliding block">
<input id=timeline type=range min=0 max=59 value=0 aria-label="Simulation frame">
<button id=play>Play</button><button id=mode>Show SECOND</button><output id=stats></output>
<p>NOTE</p>
<script>
const runs=DATA;
let trial=0,i=0,timer;
function show(){
 const [img,t,cm,contact]=runs[trial][i];
 frame.src='data:image/jpeg;base64,'+img; timeline.value=i;
 stats.textContent=(trial?'SECOND':'FIRST')+' / '+t.toFixed(2)+' s   /   '+
 cm.toFixed(1)+' cm moved   /   '+
 (contact?'Contact observed':'No contact yet');
}
function stop(){clearInterval(timer);timer=null;play.textContent='Play'}
play.onclick=()=>{if(timer)return stop();if(i===59)i=0;show();play.textContent='Pause';
timer=setInterval(()=>{i++;show();if(i===59)stop()},40)}
timeline.oninput=()=>{stop();i=+timeline.value;show()}
mode.onclick=()=>{trial=1-trial;mode.textContent=trial?'Show FIRST':'Show SECOND';show()}
show()
</script>"""


def render(path, policy=None):
    if policy:
        from imitate import predict

        start = 0.42
        angles = (predict(json.loads(policy.read_text()), start), 0.85)
        labels = (
            "04",
            "Can the robot push exactly 10 cm?",
            "Learned",
            "Fixed",
            "Pause at the end and switch controllers. The network chooses a shoulder angle"
            " once from the starting position. Neither controller sees the camera.",
        )
    else:
        start = 0.28
        angles = (0.85, 0)
        labels = (
            "03",
            "Can the robot push without falling?",
            "Push",
            "Idle arm",
            "Pause at first contact. The block starts moving when the arm reaches it.",
        )
    page = PAGE.replace("START", str(round(start * 100)))
    for key, value in zip(("LESSON", "QUESTION", "FIRST", "SECOND", "NOTE"), labels, strict=True):
        page = page.replace(key, value)
    mj = push.mj
    model = mj.MjModel.from_xml_string(push.scene())
    model.vis.headlight.ambient[:] = 0.55
    model.vis.headlight.diffuse[:] = 0.85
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
                [encoded, data.time, 100 * (data.joint("rail").qpos[0] - start), contact]
            )

        for angle in angles:
            runs.append([])
            print(push.trial(model, start, angle, sample))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page.replace("DATA", json.dumps(runs)), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args()
    render(args.output, args.policy)
