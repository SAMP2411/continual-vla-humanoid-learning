"""Free-base G1 with two calibrated simulated RGB-D cameras and DFQ pad contact."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from g1_medical import SRC, X, arm, build, ik, vec
from inspire_assets import ROOT
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import convolve1d

NAMES = ("syringe", "catheter")


def scene():
    root = build(xml_only=True)
    w = root.find("worldbody")
    torso = w.find(".//body[@name='torso_link']")
    for side, y in zip(SIDES, (0.032, -0.032)):
        ET.SubElement(
            torso,
            "camera",
            name=side,
            pos=vec([0.094, y, 0.375]),
            xyaxes="0 -1 0 .76 0 .65",
            fovy="70",
        )
    for k, n in enumerate(NAMES):
        w.remove(w.find(f"body[@name='{('gauze', 'dressing')[k]}']"))
        item = ET.SubElement(w, "body", name=n, pos=vec([SRC, (-0.19, 0.19)[k], 0.7511]))
        ET.SubElement(item, "freejoint")

        def part(pos, size, color, kind="box", mass=0):
            attr = (
                dict(contype="0", conaffinity="0")
                if not mass
                else dict(friction="1 .005 .001", condim="4")
            )
            if kind == "cylinder":
                attr["quat"] = "1 1 0 0"
            ET.SubElement(
                item,
                "geom",
                pos=vec(pos),
                size=vec(size),
                rgba=color,
                type=kind,
                mass=str(mass),
                **attr,
            )

        white = ".91 .94 .96 1"
        blue = ".06 .31 .63 1"
        if k == 0:
            part([0, 0, 0], [0.010, 0.031], white, "cylinder", 0.014)
            part([0, 0.034, 0], [0.004, 0.009], blue, "cylinder", 0.001)
            part([0, -0.035, 0], [0.006, 0.008], blue, "cylinder", 0.001)
            for s in (-1, 1):
                part([0, 0.045 * s, 0], [0.015, 0.005, 0.015], blue if s < 0 else white, mass=0.004)
            for j in range(6):
                part([0, -0.027 + j * 0.003, 0.01], [0.004, 0.0005, 0.0003], ".1 .2 .3 1")
        else:
            part([0, 0, 0], [0.015, 0.05, 0.015], ".76 .88 .95 1", mass=0.029)
            for s in (-1, 1):
                part([0, 0.046 * s, 0.0151], [0.015, 0.004, 0.0002], blue)
                part([0.007, 0, 0.0152], [0.0015, 0.042, 0.0003], ".17 .42 .65 1")
        part(
            [0, 0, (0.0105, 0.0157)[k]],
            [0.006, 0.008, 0.0003],
            (".98 .015 .68 1", "1 .39 .008 1")[k],
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def observe(m, d, r):
    points = [[], [], []]
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    for side in SIDES:
        r.update_scene(d, camera=side, scene_option=opt)
        rgb = r.render()
        r.enable_depth_rendering()
        depth = r.render()
        r.disable_depth_rendering()
        R, G, B = rgb.astype(float).transpose(2, 0, 1)
        cam = d.cam(side)
        f = 240 / np.tan(np.deg2rad(35))
        for j, mask in enumerate(
            (
                (R > 95) & (B > 60) & (G < 0.45 * B) & (G < 0.45 * R),
                (R > 95) & (G > 40) & (R > 1.55 * G) & (G > 1.7 * B),
                (G > 1.5 * R) & (G > 1.4 * B),
            )
        ):
            y, x = np.where(mask)
            p = (
                np.column_stack((x + 0.5 - 320, 239.5 - y, -f * np.ones(len(x))))
                * depth[y, x, None]
                / f
                @ cam.xmat.reshape(3, 3).T
                + cam.xpos
            )
            points[j].extend(
                p[
                    (p[:, 0] > 0.3)
                    & (p[:, 0] < 0.62)
                    & (abs(p[:, 1]) < 0.31)
                    & (abs(p[:, 2] - 0.786) < (0.002 if j == 2 else 0.13))
                ]
            )
    return [
        None
        if len(p) < 5
        else np.median(p, axis=0) - [0, 0, (0.0108, 0.016)[j]]
        if j < 2
        else (np.max(p, 0) + np.min(p, 0)) / 2
        for j, p in enumerate(points)
    ]


STEP = 1.35
END = STEP * 7 + 1.6
SIDES = ("left", "right")
REST = [0.18, 0.25, 0, -0.8, 0, 0.25, 0, 0.18, -0.25, 0, -0.8, 0, 0.25, 0]


def blend(t):
    x = np.clip(t, 0.0, 1.0)
    return x * x * x * (10 + x * (-15 + 6 * x))


def path():
    t = np.arange(0, END + 0.03, 0.01)
    feet = np.zeros((len(t), 2, 3))
    feet[:, :, 0] = -0.54
    feet[:, :, 1] = [0.077, -0.077]
    feet[:, :, 2] = 0.035
    load = np.full(len(t), 0.5)
    for i in range(7):
        a = t - 0.8 - i * STEP
        u = blend((a - 0.34) / (0.67))
        feet[:, i % 2, 0] += (0.09 if i in (0, 6) else 0.18) * u
        feet[:, i % 2, 2] += 0.030 * 4 * u * (1 - u)
        change = -0.5 if i == 0 else (-1) ** (i + 1)
        load += change * blend((a + 0.34) / 0.68)
    load += 0.5 * blend((t - 0.8 - 7 * STEP + 0.34) / 0.68)
    split = np.stack([load, 1 - load], axis=1)
    zmp = (split[:, :, None] * feet).sum(1)[:, :2] + [0.032, 0]
    # Preview the support changes with a linear inverted pendulum CoM model.
    w = np.exp(-np.abs(np.arange(-160, 161)) * 0.01 * np.sqrt(9.81 / 0.69))
    c = convolve1d(zmp, w / w.sum(), axis=0, mode="nearest")
    return feet, split, zmp, c


def run(dx=0.0, curl=0.19):
    m = scene()
    r = mj.Renderer(m, 480, 640)
    hands = mj.MjData(m)
    fingers = [
        m.actuator(s + "_" + finger + "_" + joint).id
        for s in ("L", "R")
        for finger in ("pinky", "ring", "middle", "index")
        for joint in ("proximal", "intermediate")
    ]
    start = 11.0
    d = mj.MjData(m)
    ref = mj.MjData(m)
    ids = m.actuator_trnid[:, 0]
    q = m.jnt_qposadr[ids]
    v = m.jnt_dofadr[ids]
    ref.qpos[q[:12]] = [-0.3, 0, 0, 0.6, -0.3, 0] * 2
    ref.qpos[q[15:29]] = REST
    feet, split, zmp, c = path()
    jac = np.empty((3, m.nv))
    ank = [m.body(side + "_ankle_roll_link").id for side in SIDES]
    m.actuator_gainprm[:12, 0] = 1900
    m.actuator_biasprm[:12, 1] = -1900
    m.actuator_biasprm[:12, 2] *= 2.3
    mass = m.body_subtreemass[1]
    ref.qpos[:3] = [-0.54, 0, 0.745]
    last = ref.qpos[q].copy()
    rest = last.copy()
    hands.qpos[q[15:29]] = [-1.1, -0.15, 0.2, 0.3, 0, 1.3, 0.3, -1.1, 0.15, -0.2, 0.3, 0, 1.3, -0.3]
    frames = []
    reads = [0, 0]
    blocked = [False, False]
    held = [0, 0]
    peaks = [0.0, 0.0]
    steps = np.zeros(7)
    angles = np.zeros(2)
    min_z = 1.0
    for i in range(11500):
        t = i * 0.002
        if i % 5 == 0:
            h = min(i // 5, len(c) - 1)
            for _ in range(5 if i == 0 else 2):
                for k, idx in enumerate(ank):
                    ik(
                        m,
                        ref,
                        m.body(idx).name,
                        feet[h, k],
                        np.eye(3),
                        ids[6 * k : 6 * k + 6],
                        4 if i == 0 else 2,
                    )
                mj.mj_kinematics(m, ref)
                mj.mj_comPos(m, ref)
                ref.qpos[:2] += 1.32 * (c[h] - ref.subtree_com[1, :2])
            if not i:
                d.qpos[:] = ref.qpos
                for sign, n in zip((-1, 1), NAMES):
                    d.qpos[m.jnt_qposadr[m.body(n).jntadr[0]]] += sign * dx
                mj.mj_forward(m, d)
                last = d.qpos[q].copy()
            target = ref.qpos[q].copy()
            target[:12] += (-m.actuator_biasprm[:12, 2] / 1900) * ((target - last)[:12] / 0.01)
            last = ref.qpos[q].copy()
            force = mass * 9.81 * np.r_[(c[h] - zmp[h]) / 0.69, 1.0]
            for k, idx in enumerate(ank):
                mj.mj_jac(m, ref, jac, None, feet[h, k] + [0.032, 0, -0.035], idx)
                target[:12] -= split[h, k] * (force @ jac[:, v[:12]]) / 1900
            if t >= start:
                time = t - start
                a = min(int(time / 6), 1)
                u = time - 6 * a
                name = NAMES[a]
                tick = i - 5500 - 3000 * a
                if tick % 75 == 0 and tick <= 2250:
                    obs = observe(m, d, r)
                    obj = obs[a]
                    if tick == 0:
                        if obj is None or obs[2] is None:
                            raise RuntimeError("Missing pickup or rim")
                        src = obj.copy()
                        dest = obs[2].copy()
                        dest[0] += (-0.034, 0.034)[a]
                    if obj is not None:
                        reads[a] += 1
                        if u < 1.6:
                            src = obj.copy()
                    if tick == 2250 and (
                        obj is None
                        or np.any(abs(obj[:2] - dest[:2]) > 0.012)
                        or obj[2] < dest[2] + 0.018
                    ):
                        blocked[a] = True
                        if curl:
                            raise RuntimeError("Unsafe release")
                carry = blend((u - 2.85) / 1.35)
                lower = blend((u - 1) / 0.75)
                lift = blend((u - 2.15) / 0.7)
                release = blend((u - 4.5) / 0.35)
                retreat = blend((u - 4.95) / 0.85)
                close = blend((u - 1.75) / 0.4) - release
                gap = 0.073 - 0.003 * close + 0.014 * release
                target[fingers] = curl * close
                xyz = src + (dest - src) * carry
                xyz[2] = (
                    src[2]
                    + 0.104
                    - 0.100 * lower
                    + 0.100 * lift
                    - 0.024 * blend((u - 4.2) / 0.3)
                    + 0.008 * release
                )
                if 2.15 <= u < 4.5 and obj is not None:
                    xyz += np.clip(0.26 * (xyz - obj), -0.004, 0.004)
                angle = np.arctan2(xyz[1], xyz[0])
                hands.qpos[:7] = d.qpos[:7]
                hands.qpos[q[12]] = angle
                for k in range(2):
                    arm(m, hands, k, xyz + [0, (1 - 2 * k) * gap, 0], 4)
                mix = blend(u / 0.95) - retreat
                target[12:29] = rest[12:29] + mix * (hands.qpos[q[12:29]] - rest[12:29])

        d.ctrl[:] = target
        d.ctrl[:29] += d.qfrc_bias[v[:29]] / m.actuator_gainprm[:29, 0]
        # Small-angle pitch and roll feedback distributed across supporting ankles.
        for k in range(2):
            d.ctrl[k * 6 + 4 : k * 6 + 6] += (
                split[h, k] * (1000 * d.qpos[[5, 4]] + 80 * d.qvel[[4, 3]]) / 1900
            )
        mj.mj_step(m, d)
        # Simulator truth below is used only for evaluation and replay.
        if i % 20 == 0:
            frames.append(d.qpos.copy())
        min_z = min(min_z, d.qpos[2])
        if np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
            raise RuntimeError("External force")
        step = int((t - 0.8) // STEP)
        if 0 <= step < 7:
            steps[step] = max(steps[step], d.xpos[ank[step % 2], 2] - 0.035)
        if t >= start:
            angles = np.maximum(angles, d.qpos[q[fingers]].reshape(2, 8).max(1))
            z = d.body(name).xpos[2]
            peaks[a] = max(peaks[a], z - 0.751)
            if z > 0.811:
                contacts = pads(m, d, name)
                held[a] += int(all(any(p.startswith(s) for p in contacts) for s in SIDES))
    r.close()
    placed = []
    for n in NAMES:
        body = d.body(n)
        extent = abs(body.xmat.reshape(3, 3)) @ [0.015, 0.05, 0.016]
        xyz = body.xpos - [X, 0, 0.736]
        placed.append(
            bool(
                "tray2" in pads(m, d, n)
                and np.all(abs(xyz[:2]) + extent[:2] < 0.075)
                and xyz[2] + extent[2] < 0.05
                and np.linalg.norm(body.cvel) < 0.01
            )
        )
    stats = dict(
        forward_m=round(float(d.qpos[0] - frames[0][0]), 4),
        dx=dx,
        curl=curl,
        clearance_mm=(steps * 1000).round(2).tolist(),
        min_pelvis_m=round(float(min_z), 4),
        camera_updates=reads,
        peak_flex_rad=angles.round(3).tolist(),
        lift_mm=np.round(np.array(peaks) * 1000, 1).tolist(),
        bilateral_ms=[x * 2 for x in held],
        placed=placed,
        release_check_failed=blocked,
        success=bool(
            all(placed)
            and min(held) > 300
            and min_z > 0.68
            and d.qpos[0] - frames[0][0] > 0.50
            and min(steps) > 0.01
            and not any(blocked)
        ),
    )
    print(stats, flush=True)
    return m, frames, stats


def pads(m, d, name):
    return {
        m.geom(b).name
        for pair in d.contact.geom
        for a, b in (pair, pair[::-1])
        if m.geom_bodyid[a] == m.body(name).id
    }


def render(m, frames, preview=False):
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    size = (640, 360) if preview else (1280, 720)

    def font(n):
        for family in ("segoeuib.ttf", "DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(family, n)
            except OSError:
                pass
        return ImageFont.load_default()

    title = font(24)
    label = font(15)
    with mj.Renderer(m, size[1], size[0]) as r:
        if not preview:
            proc = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1280x720",
                    "-r",
                    "25",
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(ROOT / "stride.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        for i in [68, 300, 340, 380, 485, 560] if preview else range(len(frames)):
            d.qpos[:] = frames[i]
            mj.mj_forward(m, d)
            t = i / 25
            cam.lookat[:] = (-0.02, 0, 0.68)
            cam.distance = 2.2
            cam.azimuth = 108 + t * 4
            cam.elevation = -12
            if 11 <= t < 12.5:
                cam.lookat[:] = (0.30, -0.06, 0.94)
                cam.distance = 1.22
                cam.azimuth = 122 + (t - 4) * 6
                cam.elevation = -22
            elif 12.5 <= t < 17:
                cam.lookat[:] = (0.46, -0.04, 0.78)
                cam.distance = 0.76
                cam.azimuth = 185
                cam.elevation = -58
            elif 17 <= t < 18.4:
                cam.lookat[:] = (0.32, 0.08, 0.91)
                cam.distance = 1.17
                cam.azimuth = 224 - (t - 10) * 5
                cam.elevation = -22
            elif t >= 18.4:
                cam.lookat[:] = (0.47, 0, 0.752)
                cam.distance = 0.82
                cam.azimuth = 180
                cam.elevation = -68
            r.update_scene(d, camera=cam, scene_option=opt)
            img = Image.fromarray(r.render())
            if preview:
                img.save(ROOT / f"p{i}.png")
            else:
                layer = ImageDraw.Draw(img, "RGBA")
                stage = (
                    "01    Approach workstation"
                    if t < 11
                    else "02    Grip capped syringe"
                    if t < 13.85
                    else "03    Place syringe"
                    if t < 17
                    else "04    Move catheter pack"
                    if t < 21.5
                    else "05    Release and verify"
                )
                layer.rounded_rectangle((24, 24, 407, 112), 14, fill=(10, 25, 42, 225))
                layer.text(
                    (45, 39), "G1   /   INSPIRE DFQ     /    UNASSISTED", font=label, fill="#70e0cf"
                )
                layer.text((44, 66), stage, font=title, fill="white")
                layer.rounded_rectangle((24, 652, 384, 696), 10, fill=(10, 25, 42, 215))
                layer.text(
                    (42, 664),
                    "SIMULATION    /    15 x 15 x 5 cm interior",
                    font=label,
                    fill="white",
                )
                layer.rectangle((0, 714, int(1280 * (i + 1) / len(frames)), 719), fill="#2cdbc5")
                if t >= 9:
                    r.update_scene(d, camera="left", scene_option=opt)
                    img.paste(
                        Image.fromarray(r.render()).crop((160, 0, 1120, 720)).resize((256, 192)),
                        (1000, 24),
                    )
                    layer.rectangle((1000, 216, 1255, 246), fill=(10, 25, 42, 235))
                    layer.text((1014, 221), "LEFT CAMERA   /   RGB", font=label, fill="white")
                proc.stdin.write(img.tobytes())
        if not preview:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("video failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    model, frames, stats = run()
    if not stats["success"]:
        raise RuntimeError("Reference episode failed")
    if args.video:
        render(model, frames)
    if args.check:
        del model, frames
        rows = [stats, run(-0.006)[2], run(0.006)[2], run(curl=0.0)[2]]
        (ROOT / "stride.json").write_text(json.dumps(rows, indent=2))
        if not all(row["success"] for row in rows[:3]) or any(rows[-1]["placed"]):
            raise RuntimeError("Unexpected validation outcome")
