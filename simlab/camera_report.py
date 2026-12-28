"""Build a self-contained HTML viewer from a saved camera experiment."""

import argparse
import base64
import json
from pathlib import Path

from ops import sha

PAGE = """<!doctype html><html lang="en"><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>SimLab | Camera lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101823;color:#f6fafb;font:16px/1.5 system-ui}
main{width:min(980px,94%);margin:4vh auto}a,small,output{color:#7ee1cb}a{float:right}
h1{font-size:clamp(26px,4vw,40px);margin:16px 0 0}p{color:#b8c6d6}
article,section{display:flex;gap:18px;flex-wrap:wrap;margin:20px 0}
div{background:#1b2839;border-radius:16px;padding:18px;flex:1 1 180px}
strong{font-size:26px;display:block}figure{position:relative;flex:2 1 360px;margin:0}
img{display:block;width:100%;border-radius:16px}
i{position:absolute;height:100%;top:0;border-left:2px dashed #7ee1cb}
input{width:100%;accent-color:#7ee1cb}label{font-weight:bold}
output{display:block;font:16px/2 monospace}small{letter-spacing:.1em}
</style><main><a href="https://simlab-robotics.samarthp2411.chatgpt.site">Original dashboard</a>
<small>SIMLAB / LESSON 05</small><h1>From pixels to a push</h1>
<p>Choose a trial. The dashed line marks the center of the orange pixels in a real
MuJoCo camera frame. The controller sees the estimated position once before moving.</p>
<article><div>Accurate pushes<strong id="hits"></strong></div>
<div>Mean position error<strong id="loc"></strong></div>
<div>Mean push error<strong id="err"></strong></div></article>
<label for="trial">Starting position &nbsp; <span id="start"></span></label>
<input id="trial" type="range" min="0" step="1" value="0">
<section><figure><img id="frame" alt="Camera view of the slider and arm"><i id="line"></i></figure>
<div><small>MEASURED INPUT</small><output id="pixel"></output><output id="estimate"></output>
<p>Shoulder command</p><strong id="angle"></strong>
<p>Block movement &middot; target 10 cm</p><strong id="movement"></strong>
<output id="baseline"></output></div></section>
<p>Calibration used 13 other rail positions. The exact coordinate is shown for comparison.
Lighting, block color and camera pose are fixed.</p></main>
<script>
const data=DATA, el=id=>document.getElementById(id), slider=el('trial');
const put=(id,t)=>el(id).textContent=t;
slider.max=data.rows.length-1;
put('hits',data.metrics.accurate+' / '+data.rows.length);
put('loc',(data.metrics.position_mae_m*1000).toFixed(2)+' mm');
put('err',(data.metrics.push_mae_m*100).toFixed(2)+' cm');
function update(){
 const r=data.rows[slider.value];
 el('frame').src='data:image/png;base64,'+r.frame;
 el('line').style.left=((r.pixel+.5)/320*100)+'%';
 put('start',Math.round(r.start_m*100)+' cm');
 put('pixel',r.pixel.toFixed(2)+' px');
 put('estimate',(100*r.estimate_m).toFixed(2)+' cm estimated');
 put('angle',r.angle.toFixed(3)+' rad');
 put('movement',(100*r.distance_m).toFixed(2)+' cm');
 put('baseline','Exact input: '+(data.oracle.rows[slider.value].distance_m*100).toFixed(2)+' cm');
}
slider.oninput=update;update();
</script></html>"""


def render(root):
    data = json.loads((root / "vision.json").read_text())
    for row in data["rows"]:
        path = root / f"frame-{round(row['start_m'] * 100)}.png"
        if sha(path) != data["hashes"][path.name]:
            raise ValueError("Frame checksum mismatch")
        row["frame"] = base64.b64encode(path.read_bytes()).decode()
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    (root / "index.html").write_text(PAGE.replace("DATA", payload), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    render(parser.parse_args().root)
