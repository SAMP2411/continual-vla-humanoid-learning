"""Generate an offline, read-only experiment dashboard from actual run artifacts."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from pathlib import Path
from statistics import mean

TASKS = ("red", "green", "blue")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number(value, lower=0, upper=math.inf):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected numeric metric")
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError("Metric outside valid range")
    return value


def pct(value):
    return f"{100 * value:.1f}%"


def esc(value):
    return html.escape(str(value), quote=True)


def task_rows(rows):
    if not isinstance(rows, list) or len(rows) != len(TASKS):
        raise ValueError("Expected three task evaluations")
    if tuple(row["task"] for row in rows) != TASKS:
        raise ValueError("Unexpected task order")
    for row in rows:
        number(row["success"], 0, 1)
        number(row["mean_error_m"])
        number(row["episodes"], 1)
        if not isinstance(row["episodes"], int):
            raise ValueError("Episode count must be an integer")
    return rows


def arm_run(folder):
    manifest = read(folder / "manifest.json")
    config = manifest["config"]
    if not isinstance(config, dict):
        raise ValueError("Missing run configuration")
    if not (folder / "COMPLETE").is_file():
        return dict(kind="arm", status="incomplete", config=config)
    expected = manifest["identity"]
    computed = hashlib.sha256(json.dumps(
        {k: v for k, v in config.items() if k != "device"}, sort_keys=True
    ).encode()).hexdigest()
    if expected != computed or (folder / "COMPLETE").read_text().strip() != expected:
        raise ValueError("Manifest or completion identity mismatch")
    if not (folder / "checkpoint.npz").is_file():
        raise ValueError("Missing checkpoint")
    metrics = read(folder / "metrics.json")
    if (metrics["strategy"], metrics["seed"]) != (config["strategy"], config["seed"]):
        raise ValueError("Metrics do not match manifest")
    if not isinstance(config["epochs"], int) or config["epochs"] < 1:
        raise ValueError("Invalid epoch count")
    if not isinstance(config["seed"], int) or config["seed"] < 0:
        raise ValueError("Invalid seed")
    if not isinstance(config["samples"], int) or config["samples"] < 32:
        raise ValueError("Invalid dataset size")
    if config["device"] not in ("numpy", "cpu", "cuda"):
        raise ValueError("Invalid backend")
    data_hash = metrics["dataset_sha256"]
    if not isinstance(data_hash, str) or len(data_hash) != 64 or any(c not in "0123456789abcdef" for c in data_hash):
        raise ValueError("Invalid dataset hash")
    if config["strategy"] not in ("sequential", "replay"):
        raise ValueError("Invalid strategy")
    final = number(metrics["final_success"], 0, 1)
    forgetting = number(metrics["forgetting"], 0, 1)
    stages = metrics["stage_evaluations"]
    if len(stages) != 3:
        raise ValueError("Expected three training stages")
    for stage in stages:
        task_rows(stage)
    if not math.isclose(final, mean(r["success"] for r in stages[-1]), abs_tol=1e-10):
        raise ValueError("Reported final success does not match evaluations")
    expected_f = mean(max(0., max(stages[s][t]["success"] for s in range(t, 3))
                          - stages[-1][t]["success"]) for t in range(3))
    if not math.isclose(forgetting, expected_f, abs_tol=1e-10):
        raise ValueError("Reported forgetting does not match evaluations")
    history = metrics["history"]
    if len(history) != 3 * config["epochs"]:
        raise ValueError("Epoch coverage mismatch")
    for i, h in enumerate(history, 1):
        if h["epoch"] != i or h["stage"] != (i - 1) // config["epochs"]:
            raise ValueError("Epoch sequence mismatch")
        number(h["loss"])
    return dict(kind="arm", status="complete", config=config, metrics=metrics)


def balance_run(folder):
    metrics = read(folder / "metrics.json")
    if "holdout" not in metrics or "gains" not in metrics:
        raise ValueError("Not a balance experiment")
    if not (folder / "release.json").is_file():
        return dict(kind="balance", status="incomplete")
    release = read(folder / "release.json")
    if sha(folder / "metrics.json") != release["metrics"]:
        raise ValueError("Balance metrics checksum mismatch")
    number(metrics["holdout"]["recovered"], 0, 4)
    number(metrics["baseline"]["recovered"], 0, 4)
    number(metrics["holdout"]["loss"])
    number(metrics["baseline"]["loss"])
    if metrics["holdout"]["recovered"] != 4:
        raise ValueError("Balance release did not pass all four holdouts")
    if len(metrics["gains"]) != 2:
        raise ValueError("Invalid controller gains")
    for g in metrics["gains"]:
        number(g)
    return dict(kind="balance", status="complete", metrics=metrics)


def registry_run(folder):
    key = read(folder / "active.json")["model"]
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid active model identifier")
    release = folder / key
    data = read(release / "release.json")
    if sha(release / "checkpoint.npz") != key or data["sha256"] != key:
        raise ValueError("Active model checksum mismatch")
    heldout = task_rows(data["heldout"])
    minimum = number(data["min_task_success"], 0, 1)
    maximum = number(data["max_forgetting"], 0, 1)
    metrics = read(release / "metrics.json")
    if min(r["success"] for r in heldout) < minimum or number(metrics["forgetting"], 0, 1) > maximum:
        raise ValueError("Stored release does not meet its quality gate")
    return dict(kind="registry", status="complete", key=key, metrics=data,
                forgetting=metrics["forgetting"])


def collect(roots):
    results = []
    visited = set()
    for root in map(Path, roots):
        if not root.is_dir():
            raise ValueError(f"Run directory does not exist: {root}")
        dirs = {root}
        for filename in ("manifest.json", "metrics.json", "active.json"):
            dirs.update(p.parent for p in root.rglob(filename))
        for folder in sorted(dirs):
            if folder.resolve() in visited or folder.is_symlink():
                continue
            visited.add(folder.resolve())
            # Registry copies are not independent training runs.
            if (folder.parent / "active.json").is_file():
                continue
            if (folder / "active.json").is_file():
                kind, parse = "registry", registry_run
            elif (folder / "manifest.json").is_file():
                kind, parse = "arm", arm_run
            elif (folder / "metrics.json").is_file():
                kind, parse = "balance", balance_run
            else:
                continue
            label = str(folder.relative_to(root)) if folder != root else folder.name
            try:
                entry = parse(folder)
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
                entry = dict(kind=kind, status="invalid", error=str(exc))
            entry["label"] = root.name + "/" + label if folder != root else root.name
            results.append(entry)
    return results


def groups(results):
    """Only compare runs with matching training config and distinct seed coverage."""
    buckets = {}
    for entry in results:
        if entry["kind"] != "arm" or entry["status"] != "complete":
            continue
        c, m = entry["config"], entry["metrics"]
        key = json.dumps({k:v for k,v in c.items() if k not in ("strategy", "seed")}, sort_keys=True)
        pair = buckets.setdefault(key, {})
        pair.setdefault(m["strategy"], {}).setdefault(m["seed"], []).append(m)
    out = []
    for key, pair in buckets.items():
        seq, replay = pair.get("sequential", {}), pair.get("replay", {})
        # Exclude duplicate seeds rather than selecting whichever result looks better.
        seeds = sorted(s for s in seq.keys() & replay.keys() if len(seq[s]) == len(replay[s]) == 1)
        if seeds:
            out.append((json.loads(key), seeds, [
                (name, mean(data[s][0]["final_success"] for s in seeds),
                 mean(data[s][0]["forgetting"] for s in seeds))
                for name, data in (("Sequential", seq), ("Replay", replay))
            ]))
    return out


def bar(value, color=""):
    return f'<div class="bar" role="img" aria-label="{pct(value)}"><i class="{color}" style="width:{value*100:.3f}%"></i></div>'


def comparison_cards(results):
    cards = []
    for config, seeds, rows in groups(results):
        cards.append('<section class="panel"><h2>Matched-seed comparison</h2>'
                     f'<p class="muted">{esc(config.get("device"))} · {esc(config.get("epochs"))} epochs/task · '
                     f'{esc(config.get("samples"))} samples/task · seeds {esc(", ".join(map(str,seeds)))}</p>'
                     '<div class="comparison"><div><h3>Final task success</h3>' +
                     "".join(f'<div class="barlabel">{name}<strong>{pct(s)}</strong></div>{bar(s,"green" if name=="Replay" else "")}' for name,s,_ in rows) +
                     '</div><div><h3>Forgetting (lower is better)</h3>' +
                     "".join(f'<div class="barlabel">{name}<strong>{pct(f)}</strong></div>{bar(f,"green" if name=="Replay" else "")}' for name,_,f in rows) +
                     '</div></div></section>')
    return "".join(cards) or '<p class="muted">No complete, uniquely matched sequential/replay seed pairs found.</p>'


def render_entry(entry):
    kind, status = entry["kind"], entry["status"]
    title = esc(entry["label"])
    start = f'<details class="run" data-kind="{kind}" data-status="{status}"><summary><span class="tag {status}">{status}</span><b>{title}</b><span class="muted">{kind}</span></summary><div class="body">'
    if status != "complete":
        return start + f'<p>{esc(entry.get("error", "No completion or release marker; excluded from comparisons."))}</p></div></details>'
    m = entry["metrics"]
    if kind == "arm":
        c = entry["config"]
        rows = "".join(f'<tr><th>Stage {i+1}</th>'+ "".join(
            f'<td><div class="heat" style="--v:{x["success"]:.3f}">{pct(x["success"])}</div><small>{x["mean_error_m"]*100:.2f} cm</small></td>'
            for x in row) + '</tr>' for i,row in enumerate(m["stage_evaluations"]))
        history = m["history"]
        data = ",".join(f'{x["loss"]:.8g}' for x in history)
        body = f'<div class="metrics"><div><small>Final success</small><strong>{pct(m["final_success"])}</strong></div><div><small>Forgetting</small><strong>{pct(m["forgetting"])}</strong></div><div><small>Epochs</small><strong>{len(history)}</strong></div></div>'
        body += f'<p class="muted">{esc(c["strategy"])} · seed {esc(c["seed"])} · {esc(c["device"])} · {esc(c["samples"])} samples/task</p><h3>Training loss</h3><canvas class="loss" data-loss="{data}" width="800" height="180" aria-label="Loss per epoch"></canvas>'
        body += f'<h3>Task retention matrix</h3><table><thead><tr><th></th><th>Red</th><th>Green</th><th>Blue</th></tr></thead><tbody>{rows}</tbody></table><p class="muted">Cells show success and mean reaching error. Dataset SHA-256: <code>{esc(m["dataset_sha256"])}</code></p>'
    elif kind == "balance":
        body = f'<div class="metrics"><div><small>Tuned controller</small><strong>{m["holdout"]["recovered"]}/4</strong></div><div><small>Motor-off baseline</small><strong>{m["baseline"]["recovered"]}/4</strong></div><div><small>Gains (Kp, Kd)</small><strong>{esc(m["gains"])}</strong></div></div><p>Fixed-foot, one-hinge balance; not walking. Stored metrics checksum matched. No physics replay was performed by this dashboard.</p>'
    else:
        body = f'<p>Active checkpoint <code>{esc(entry["key"])}</code></p><div class="metrics">'+ "".join(f'<div><small>{esc(r["task"])} holdout · {r["episodes"]} episodes</small><strong>{pct(r["success"])}</strong></div>' for r in m["heldout"]) + '</div>'
        body += f'<p>Stored gate: every task ≥ {pct(m["min_task_success"])}; forgetting ≤ {pct(m["max_forgetting"])}. Checkpoint checksum matched.</p>'
    return start + body + '</div></details>'


def report(results, out):
    counts = {s:sum(r["status"] == s for r in results) for s in ("complete","incomplete","invalid")}
    cards = comparison_cards(results)
    entries = "".join(render_entry(r) for r in results) or '<p>No run artifacts found.</p>'
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Robotics experiment dashboard</title>
<style>
:root{color-scheme:dark;--bg:#0e151d;--panel:#17222d;--border:#2c3c4b;--text:#e9f1f8;--muted:#a4b4c3;--green:#57cfa7}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:32px 22px 64px}header{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:24px}h1{font-size:clamp(25px,4vw,36px);line-height:1.15;margin:6px 0}h2{font-size:19px;margin:0 0 6px}h3{font-size:15px;margin:14px 0 6px}.muted,small{color:var(--muted)}p{margin:8px 0 16px}.eyebrow{font-weight:600;color:var(--green);font-size:12px;letter-spacing:.08em;text-transform:uppercase}.panel,.run{background:var(--panel);border:1px solid var(--border);border-radius:11px;padding:20px;margin:12px 0}.metrics,.comparison{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}.metrics>div{background:#101b25;border-radius:8px;padding:14px}.metrics strong{display:block;font-size:25px;line-height:1.3;margin-top:3px}.barlabel{display:flex;justify-content:space-between;gap:10px;margin:10px 0 4px}.bar{height:12px;background:#233446;border-radius:5px;overflow:hidden}.bar i{display:block;height:100%;background:#7c9bc3}.bar i.green{background:var(--green)}summary{cursor:pointer;display:flex;align-items:center;gap:12px;flex-wrap:wrap;list-style:none}summary::after{content:"＋";margin-left:auto;color:var(--muted)}details[open] summary::after{content:"−"}.tag{border-radius:12px;padding:3px 9px;font-size:11px;font-weight:600;background:#344351}.tag.complete{background:#153e35;color:#a6f2d6}.tag.invalid{background:#512d34;color:#ffb6bc}.tag.incomplete{background:#493b23;color:#f8d491}.body{padding-top:18px}.filters{display:flex;gap:10px;flex-wrap:wrap;margin:15px 0}input,select{background:#15232f;border:1px solid #425466;border-radius:7px;padding:10px;color:var(--text);font:inherit}input{flex:1;min-width:180px}canvas{width:100%;height:auto;background:#111b26;border-radius:6px}table{width:100%;border-collapse:collapse;table-layout:fixed}td,th{padding:9px;text-align:center;border-bottom:1px solid var(--border)}.heat{background:rgba(62,202,156,calc(.12 + var(--v)*.45));padding:10px;border-radius:5px;font-weight:700}code{overflow-wrap:anywhere;font-size:12px}footer{margin-top:24px;color:var(--muted);font-size:12px}[hidden]{display:none!important}@media(max-width:600px){main{padding:20px 12px}.panel,.run{padding:13px}.heat{padding:6px}td,th{padding:4px}summary{gap:7px}small{font-size:11px}}
</style><main><header><div><div class="eyebrow">Continual learning lab</div><h1>Experiment dashboard</h1><p class="muted">Local run artifacts · read-only · offline</p></div></header>
<div class="metrics"><div><small>Complete records</small><strong>__COMPLETE__</strong></div><div><small>Incomplete records</small><strong>__INCOMPLETE__</strong></div><div><small>Invalid records</small><strong>__INVALID__</strong></div></div>
__CARDS__<h2 style="margin-top:28px">Run explorer</h2><div class="filters"><input id="query" placeholder="Search runs" aria-label="Search runs"><select id="kind" aria-label="Experiment type"><option value="">All types</option><option value="arm">Arm learning</option><option value="balance">Balance control</option><option value="registry">Model registry</option></select><select id="status" aria-label="Run status"><option value="">All statuses</option><option>complete</option><option>incomplete</option><option>invalid</option></select></div><p id="count" class="muted"></p><div id="runs">__ENTRIES__</div><footer>Artifact consistency checks are not authenticity signatures. Results are not proof of full humanoid locomotion, general-purpose VLA, or physical robot performance. Runs with different configs, duplicate seeds, or missing pairs are excluded from matched-seed comparisons.</footer></main>
<script>
const q=document.getElementById('query'),k=document.getElementById('kind'),s=document.getElementById('status'),runs=[...document.querySelectorAll('.run')];function filter(){let n=0;for(const r of runs){r.hidden=!(r.textContent.toLowerCase().includes(q.value.toLowerCase())&&(!k.value||r.dataset.kind===k.value)&&(!s.value||r.dataset.status===s.value));if(!r.hidden)n++}document.getElementById('count').textContent=n+' of '+runs.length+' records'}q.addEventListener('input',filter);k.addEventListener('change',filter);s.addEventListener('change',filter);filter();
for(const c of document.querySelectorAll('canvas.loss')){const a=c.dataset.loss.split(',').map(Number),ctx=c.getContext('2d'),w=c.width,h=c.height,hi=a.reduce((m,v)=>Math.max(m,v),1e-12);ctx.strokeStyle='#34495c';ctx.fillStyle='#a4b4c3';ctx.font='12px system-ui';for(let i=0;i<5;i++){let y=16+i*(h-40)/4;ctx.beginPath();ctx.moveTo(58,y);ctx.lineTo(w-12,y);ctx.stroke();ctx.fillText((hi*(1-i/4)).toExponential(1),5,y+4)}ctx.fillText('Epoch 1',58,h-5);ctx.fillText('Epoch '+a.length,w-80,h-5);ctx.beginPath();ctx.strokeStyle='#57cfa7';ctx.lineWidth=2;for(let i=0;i<a.length;i++){let x=58+i*(w-70)/Math.max(1,a.length-1),y=16+(1-a[i]/hi)*(h-40);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)}ctx.stroke()}
</script></html>"""
    for key, value in (("COMPLETE",counts["complete"]),("INCOMPLETE",counts["incomplete"]),
                       ("INVALID",counts["invalid"]),("CARDS",cards),("ENTRIES",entries)):
        page = page.replace("__"+key+"__",str(value))
    Path(out).write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", nargs="+", required=True, help="One or more experiment directories")
    parser.add_argument("--out", default="experiment-dashboard.html")
    args = parser.parse_args()
    entries = collect(args.root)
    report(entries, args.out)
    print(f"Dashboard written: {Path(args.out).resolve()} ({len(entries)} records)")


if __name__ == "__main__":
    main()
