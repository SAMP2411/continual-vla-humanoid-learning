"""Replay a fresh full episode at 25 fps using recorded simulator states."""

import subprocess
from pathlib import Path

import mujoco as mj
from auto_sort import Autonomous, Fault
from g1_coil import episode, scene


def record(seed=1002):
    m = scene(wide=True)
    agent = Autonomous()
    fault = Fault(seed)
    fault.original = m.geom_friction[[m.geom(n).id for n in ("thumb", "index")]]
    with mj.Renderer(m, 480, 640) as r:
        _, frames, result = episode(
            m, r, seed, 1, None, None, agent, None, None, gait={}, fault=fault
        )
    if not (
        result["success"]
        and fault.slipped
        and agent.result["held"] >= 200
        and agent.result["lift"] > 75
        and agent.result["retry_min_z"] > 0.68
    ):
        raise RuntimeError("Demo did not pass")
    render(m, frames, "retry.mp4", agent.alarm)


def catheter(seed=4003):
    from dual_sort import Both

    m = scene(wide=True)
    m.vis.quality.shadowsize = 2048
    m.vis.quality.offsamples = 4
    fault = Fault(seed, item=1)
    fault.original = m.geom_friction[[m.geom(n).id for n in ("thumb", "index")]]
    with mj.Renderer(m, 480, 640) as r:
        agent = Both(r)
        _, frames, result = episode(
            m, r, seed, 1, None, None, agent, None, None, gait={}, fault=fault
        )
    retry = agent.retries[1]
    if not (
        result["success"]
        and fault.slipped
        and fault.duration_ms == 220
        and retry
        and retry["held"] >= 200
        and retry["lift"] > 75
        and retry["retry_min_z"] > 0.68
        and retry["retry_peak"] < 10
    ):
        raise RuntimeError("Catheter replay failed")
    print(fault.drop, retry, flush=True)
    render(m, frames, "catheter.mp4", agent.alarms[1])


def render(m, frames, filename, alarm):
    output = Path(__file__).parent / "runs/dashboard" / filename
    output.parent.mkdir(exist_ok=True, parents=True)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "640x360",
        "-r",
        "25",
        "-i",
        "-",
        "-threads",
        "2",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with mj.Renderer(m, 360, 640) as r, subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for i, frame in enumerate(frames):
            d.qpos[:] = frame
            mj.mj_forward(m, d)
            t = i / 25
            if t < 11:
                cam.lookat[:] = (-0.02, 0, 0.68)
                cam.distance, cam.azimuth, cam.elevation = 2.2, 110 + t * 4, -12
            elif t < 17.5:
                cam.lookat[:] = (0.42, -0.18, 0.79)
                cam.distance, cam.azimuth, cam.elevation = 0.48, 200, -28
            else:
                cam.lookat[:] = (0.45, 0.04, 0.77)
                cam.distance, cam.azimuth, cam.elevation = 0.8, 180, -62
            r.update_scene(d, camera=cam, scene_option=opt)
            encoder.stdin.write(r.render().tobytes())
    if encoder.returncode:
        raise RuntimeError("Video encoding failed")
    print(output, len(frames), alarm)


if __name__ == "__main__":
    record()
