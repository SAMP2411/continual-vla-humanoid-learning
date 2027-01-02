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
    output = Path(__file__).parent / "runs/dashboard/retry.mp4"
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
    print(output, len(frames), agent.alarm)


if __name__ == "__main__":
    record()
