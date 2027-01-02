"""Marker-free sorting with a right DFQ pinch and articulated tubing."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from g1_medical import SRC, X, build, ik, vec
from g1_stride import REST, SIDES, STEP, blend, path
from inspire_assets import ROOT
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

NAMES = ("syringe", "catheter")
DIGITS = ["R_thumb_" + j for j in ("proximal_base", "proximal", "intermediate", "distal")] + [
    "R_index_proximal",
    "R_index_intermediate",
]
ROT = Rotation.from_euler("ZYZ", [np.pi / 2, np.pi / 2, -1.12]).as_matrix()
PAD = [0.202, 0.059, 0.028]
OPEN = np.array([1.1474, 0.0844, 0.7518, 0.5327, 0.4623, 0.5474])
CLOSED = np.array(
    [[1.133, 0.3797, 0.3887, 0.2369, 0.4864, 0.8174], [1.125, 0.543, 0.201, 0.005, 0.545, 0.867]]
)


def scene(wide=False, xml_only=False):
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

    for b in w.iter("body"):
        for g in list(b.findall("geom")):
            if g.get("name", "").startswith(
                tuple(s + f for s in SIDES for f in ("index", "pinky", "middle", "ring"))
            ):
                b.remove(g)
    sensor = ET.SubElement(root, "sensor")
    for n, label, p in zip(
        [DIGITS[3], DIGITS[5]], ["thumb", "index"], [[0.016, 0.008, -0.006], [0, 0.037, -0.005]]
    ):
        ET.SubElement(
            w.find(f".//body[@name='{n}']"),
            "geom",
            type="sphere",
            name=label,
            pos=vec(p),
            size=".0075",
            mass="0",
            friction="1.4 .005 .001",
            priority="2",
            condim="6",
            rgba=".15 .19 .22 1",
            solref=".004 1",
        )
        ET.SubElement(
            w.find(f".//body[@name='{n}']"),
            "site",
            name=label,
            pos=vec(p),
            size=".009",
            rgba="0 0 0 0",
        )
        ET.SubElement(sensor, "touch", name=label, site=label)
    w.find("geom[@name='tray2']").attrib.update(condim="6", friction="1 .005 .002", priority="1")
    # Reinforce the tray from beneath, keeping its interior dimensions.
    w.find("geom[@name='tray2']").attrib.update(size=".081 .081 .010", pos=vec([X, 0, 0.726]))
    if wide:
        w.find("geom[@name='tray0']").set("size", vec([0.142, 0.089, 0.003]))
        for side in (-1, 1):
            w.find(f"geom[@name='end0{side}']").set("pos", vec([SRC + side * 0.139, -0.19, 0.742]))
    white = ".88 .92 .96 1"
    for k, n in enumerate(NAMES):
        w.remove(w.find(f"body[@name='{('gauze', 'dressing')[k]}']"))
        y = (-0.19, 0.19)[k]
        item = ET.SubElement(w, "body", name=n, pos=vec([SRC, y, 0.754 if not k else 0.753]))
        ET.SubElement(item, "freejoint")
        for s in (-1, 1):
            ET.SubElement(
                w,
                "geom",
                type="box",
                name=f"rail{k}_{s}",
                pos=vec([SRC, y + s * (0.031 if not k else 0.022), 0.743 if k else 0.740]),
                size=vec([0.13 if wide and not k else 0.055, 0.004, 0.007 if k else 0.004]),
                rgba=".21 .34 .47 1",
            )

    def tube(b, y, r, half_length, mass, color=white, kind="cylinder"):
        ET.SubElement(
            b,
            "geom",
            type=kind,
            pos=vec([0, y, 0]),
            quat="1 1 0 0",
            size=vec([r, half_length]),
            mass=str(mass),
            rgba=color,
            condim="4",
            friction="1 .004 .001",
        )

    barrel = w.find("body[@name='syringe']")
    tube(barrel, 0, 0.010, 0.038, 0.011)
    tube(barrel, -0.046, 0.004, 0.008, 0.001, ".31 .4 .5 1")
    tube(barrel, 0.039, 0.013, 0.001, 0.001)
    tube(barrel, 0.047, 0.004, 0.007, 0.001)
    tube(barrel, 0.055, 0.009, 0.001, 0.001)
    for j in range(15):
        ET.SubElement(
            barrel,
            "geom",
            type="box",
            pos=vec([0, -0.031 + j * 0.004, 0.0099]),
            size=vec([0.004 if j % 5 == 0 else 0.002, 0.00035, 0.0002]),
            mass="0",
            contype="0",
            conaffinity="0",
            rgba=".07 .11 .16 1",
        )
    tube(barrel, 0.028, 0.0101, 0.002, 0, ".12 .18 .23 1")
    tube(item, 0, 0.003, 0.006, 0.0007, kind="capsule")
    for s in [-1, 1]:
        b = item
        for j in range(16):
            b = ET.SubElement(
                b, "body", name=f"flex{s}_{j}", pos=vec([0, s * (0.006 if j == 0 else 0.012), 0])
            )
            b.set(
                "axisangle",
                vec(
                    [
                        0,
                        0,
                        1,
                        [
                            0.109,
                            0.111,
                            0.115,
                            0.219,
                            0.384,
                            0.561,
                            0.695,
                            0.741,
                            0.682,
                            0.549,
                            0.386,
                            0.237,
                            0.144,
                            0.148,
                            0.15,
                            0.151,
                        ][j],
                    ]
                ),
            )
            ET.SubElement(
                b,
                "joint",
                type="ball",
                damping=".00015",
                stiffness=".009",
                armature=".0000005",
                limited="true",
                range="0 .65",
            )
            tube(b, s * 0.006, 0.003, 0.005, 0.00024, kind="capsule")
            if j == 15 and s > 0:
                tube(b, 0.014, 0.005, 0.005, 0.0004, ".58 .74 .8 1")
    if xml_only:
        return root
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
            ((R > 0.77 * B) & (R > 65), (R > 0.77 * B) & (R > 65), (G > 1.5 * R) & (G > 1.4 * B))
        ):
            y, x = np.where(mask)
            p = (
                np.column_stack((x + 0.5 - 320, 239.5 - y, -f * np.ones(len(x))))
                * depth[y, x, None]
                / f
                @ cam.xmat.reshape(3, 3).T
                + cam.xpos
            )
            if j == 2:
                keep = (abs(p[:, 2] - 0.786) < 0.002) & (abs(p[:, 1]) < 0.12)
            else:
                keep = (
                    (abs(p[:, 1] - (-0.19, 0.19)[j]) < 0.064)
                    & (p[:, 2] > 0.745)
                    & (p[:, 2] < 0.767)
                )
            points[j].extend(p[keep & (p[:, 0] > 0.35) & (p[:, 0] < 0.60)])
    out = []
    for j, pts in enumerate(points):
        if len(pts) < 8:
            out.append(None)
            continue
        p = np.array(pts)
        center = (p.min(0) + p.max(0)) / 2
        if j != 2:
            if j:
                p = p[abs(p[:, 1] - center[1]) < 0.009]
                p = p[np.abs(p[:, 0] - SRC) < 0.015]
                if len(p) < 4:
                    out.append(None)
                    continue
            radius = (0.01, 0.003)[j]
            top = np.percentile(p[:, 2], 96)
            center[0] = np.median(p[p[:, 2] > top - 0.001, 0])
            center[2] = top - radius
        out.append(center)
    return out


def run(
    dx=12,
    curl=1.0,
    hook=None,
    policy=None,
    servo=None,
    recovery=None,
    trial=None,
):
    m = scene(wide=getattr(servo, "wide", False))
    with mj.Renderer(m, 480, 640) as r:
        return episode(m, r, dx, curl, hook, policy, servo, recovery, trial)


def episode(
    m, r, dx, curl, hook, policy, servo, recovery, trial, gait=None, fault=None, catheter_xy=None
):
    hands = mj.MjData(m)
    fingers = [m.actuator(n).id for n in DIGITS]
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
    held = [0, 0]
    peaks = [0.0, 0.0]
    steps = np.zeros(7)
    bend = 0.0
    errors = []
    initial = []
    min_z = 1.0
    rng = np.random.default_rng(dx)
    offset = rng.uniform([-0.011, -0.006], [0.011, 0.006])
    forces = np.zeros((2, 2))
    updates = [0, 0]
    # Repeat only the closure trajectory. Physics time and object states keep advancing.
    delay = 0
    for physical in range(15400):
        i = physical - delay
        if i >= 13000:
            break
        if recovery is not None and i in (6575, 9575):
            item = (i - 6575) // 3000
            if recovery(item, d):
                delay += 200
                i -= 200
                if policy is not None:
                    choice = policy(item, 875, r, d)
        if trial is not None and i in (6925, 9925):
            item = (i - 6925) // 3000
            if trial.retry(item, d):
                delay += 925
                i -= 925
                fresh = observe(m, d, r)[item]
                trial.fresh = fresh is not None
                if fresh is not None:
                    src = fresh
        t = i * 0.002
        if i % 5 == 0:
            h = min(i // 5, len(c) - 1)
            cached = gait is not None and i in gait
            if not cached:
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
                addr = m.jnt_qposadr[m.body("syringe").jntadr[0]]
                d.qpos[addr : addr + 2] += offset
                if catheter_xy is not None:
                    root = m.jnt_qposadr[m.body("catheter").jntadr[0]]
                    d.qpos[root : root + 2] += catheter_xy
                if trial is not None:
                    trial.randomize(m, d, rng)
                mj.mj_forward(m, d)
                last = d.qpos[q].copy()
            if cached:
                target = gait[i].copy()
            else:
                target = ref.qpos[q].copy()
                target[:12] += (-m.actuator_biasprm[:12, 2] / 1900) * ((target - last)[:12] / 0.01)
                last = ref.qpos[q].copy()
                force = mass * 9.81 * np.r_[(c[h] - zmp[h]) / 0.69, 1.0]
                for k, idx in enumerate(ank):
                    mj.mj_jac(m, ref, jac, None, feet[h, k] + [0.032, 0, -0.035], idx)
                    target[:12] -= split[h, k] * (force @ jac[:, v[:12]]) / 1900
                if gait is not None and i:
                    gait[i] = target.copy()
            if t >= start:
                time = t - start
                a = min(int(time / 6), 1)
                u = time - 6 * a
                name = NAMES[a]
                tick = i - 5500 - 3000 * a
                if tick == 0:
                    hands.qpos[q[22:29]] = (
                        [-1.0, -0.17, 0.64, 0.63, -1.68, 1.45, 1.29]
                        if a
                        else [-1.1, 0.15, -0.2, 0.3, 0, 1.3, -0.3]
                    )
                    obs = observe(m, d, r)
                    src = obs[a]
                    dest = obs[2]
                    if dest is None:
                        raise RuntimeError("Missing rim")
                    dest[0] += (-0.05, 0.009)[a]
                    if src is None:
                        raise RuntimeError("No cylinder in tray")
                if (
                    getattr(trial, "track_roll", False)
                    and a == 0
                    and a in trial.retries
                    and tick in (550, 600)
                ):
                    updated = observe(m, d, r)[a]
                    if updated is not None and np.linalg.norm(updated[:2] - src[:2]) < 0.035:
                        trial.refinements.append((updated[:2] - src[:2]).tolist())
                        src = updated
                if tick and tick % (150 if fault else 100) == 0 and tick <= 2250:
                    rim = observe(m, d, r)[2]
                    if rim is not None:
                        rim[0] += (-0.05, 0.009)[a]
                        if np.linalg.norm(rim[:2] - dest[:2]) < 0.009:
                            dest[:2] += 0.15 * (rim[:2] - dest[:2])
                            updates[a] += 1
                if curl and tick in (1150, 2100, 2250):
                    center = (d.geom("thumb").xpos + d.geom("index").xpos) / 2
                    if not {"thumb", "index"} <= {
                        m.geom(g).name for g in d.contact.geom.flatten()
                    } or (tick >= 2100 and np.linalg.norm(center[:2] - dest[:2]) > 0.01):
                        raise RuntimeError("Pinch or alignment lost")
                carry = blend((u - 2.85) / 1.35)
                lower = blend((u - 1) / 0.75)
                lift = blend((u - 2.15) / 0.7)
                release = blend((u - 4.5) / 0.35)
                retreat = blend((u - 4.95) / 0.85)
                close = blend((u - 1.75) / 0.4) - release
                xyz = src + (dest - src) * carry
                xyz[2] = (
                    src[2]
                    + 0.1
                    - 0.1 * lower
                    + 0.1 * lift
                    - (0.034 if not a else 0.031) * blend((u - 4.2) / 0.3)
                )
                hands.qpos[:7] = d.qpos[:7]
                hands.qpos[q[12]] = 0.5 + (1.92 if a else 2.2) * xyz[1]
                previous = hands.qpos[q[22:29]].copy()
                ik(
                    m,
                    hands,
                    "right_wrist_yaw_link",
                    xyz - ROT @ PAD,
                    ROT,
                    ids[22:29],
                    3 if fault else 6,
                )

                if tick:
                    hands.qpos[q[22:29]] = np.clip(
                        hands.qpos[q[22:29]], previous - 0.045, previous + 0.045
                    )
                mix = blend(u / 0.95) - retreat
                target[12] = mix * hands.qpos[q[12]]
                target[22:29] = rest[22:29] + mix * (hands.qpos[q[22:29]] - rest[22:29])
                if a:
                    target[22] -= 0.21 * 4 * mix * (1 - mix)
                selected = a
                if policy is not None:
                    if tick == 0:
                        choice = 2
                    if tick in (800, 1200, 1600, 2000, 2200):
                        action = policy(a, tick, r, d)
                        if tick == 2200:
                            if action != 2 and not (
                                trial and trial.permit_release(a, d, dest, updates[a])
                            ):
                                raise RuntimeError("No release command")
                        else:
                            choice = action
                    selected = choice
                target[fingers] = mix * (
                    OPEN if selected == 2 else OPEN + curl * close * (CLOSED[selected] - OPEN)
                )
                if hook is not None and tick % 100 == 0 and tick < 3000:
                    hook(a, tick, r, d, q, fingers, target, mix, close)
                for digit in ("middle", "ring", "pinky"):
                    for joint in ("proximal", "intermediate"):
                        target[m.actuator("R_" + digit + "_" + joint).id] = 1.45 * mix

                if fault is not None:
                    fault.apply(m, d, a, tick, target, fingers)
                if servo is not None:
                    if hasattr(servo, "sense"):
                        servo.physics_hook = fault.advance if fault is not None else None
                        servo.sense(m, d, a, close, target, hands, frames, forces)
                    elif getattr(servo, "wide", False):
                        servo.recover(m, d, a, tick, target, hands, frames, forces)
                    else:
                        servo(m, d, a, tick, target)
                if trial is not None:
                    trial.step(m, d, a, tick, target, fingers)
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
            forces[a] = np.maximum(forces[a], [d.sensor(k).data[0] for k in ("thumb", "index")])
            if tick == 0 and i % 5 == 0:
                initial.append(d.body(name).xpos.copy())
                errors.append(float(np.linalg.norm(src - initial[-1]) * 1000))
            z = d.body(name).xpos[2]
            peaks[a] = max(peaks[a], z - initial[a][2])
            if z > 0.811:
                held[a] += int({"index", "thumb"} <= contacts(m, d, name))
                if a and 2.85 <= u < 4.2:
                    bend = max(bend, max(z - d.body(f"flex{s}_15").xpos[2] for s in (-1, 1)))

    placement_checks = []
    margin, placed = placement(m, d, placement_checks)

    stats = dict(
        min_pelvis_m=round(float(min_z), 4),
        seed=dx,
        offset_mm=(offset * 1000).round(2).tolist(),
        peak_N=forces.round(3).tolist(),
        rim_updates=updates,
        curl=curl,
        pose_error_mm=np.round(errors, 2).tolist(),
        lift_mm=np.round(np.array(peaks) * 1000, 1).tolist(),
        two_pad_ms=[i * 2 for i in held],
        sag_mm=round(float(bend * 1000), 2),
        clearance_mm=margin,
        placement_checks=placement_checks,
        placed=placed,
        walk_m=round(float(d.qpos[0] - frames[0][0]), 4),
        success=bool(
            all(placed)
            and forces.max() < 10
            and forces.min() > 0
            and min(updates) > 10
            and min(held) > 300
            and min_z > 0.68
            and min(steps) > 0.01
            and bend > 0.004
            and d.qpos[0] - frames[0][0] > 0.50
        ),
    )
    print(stats, flush=True)
    return m, frames, stats


def contacts(m, d, name):
    return {
        m.geom(b).name
        for pair in d.contact.geom
        for a, b in (pair, pair[::-1])
        if m.body_rootid[m.geom_bodyid[a]] == m.body(name).id
    }


def render(m, frames, preview=False):
    # Use finer shadows for the replay without changing the observation images.
    m.vis.quality.shadowsize = 4096
    m.vis.headlight.diffuse[:] = 0.23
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
                    str(ROOT / "coil.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        for i in [334, 352, 490, 505, 558] if preview else range(len(frames)):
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
            if t > 22:
                cam.distance = 0.48
                cam.elevation = -80
            if 12.35 < t < 14.8 or 18.35 < t < 20.8:
                center = (d.geom("thumb").xpos + d.geom("index").xpos) / 2
                cam.lookat[:] = center + [0, 0, 0.025]
                cam.distance = 0.335
                cam.azimuth = 212 if t < 17 else 152
                cam.elevation = -12
            r.update_scene(d, camera=cam, scene_option=opt)
            img = Image.fromarray(r.render())
            if preview:
                img.save(ROOT / f"pin{i}.png")
            else:
                layer = ImageDraw.Draw(img, "RGBA")
                stage = (
                    "01    Approach workstation"
                    if t < 11
                    else "02    Grip capped syringe"
                    if t < 13.85
                    else "03    Place syringe"
                    if t < 17
                    else "04    Lift flexible tube"
                    if t < 21.5
                    else "05    Release and verify"
                )
                layer.rounded_rectangle((24, 24, 407, 112), 14, fill=(10, 25, 42, 225))
                layer.text(
                    (45, 39),
                    "G1   /   INSPIRE DFQ     /    RIGHT PINCH",
                    font=label,
                    fill="#70e0cf",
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


def placement(m, d, checks=None):
    margin = []
    placed = []
    for n in NAMES:
        body = d.body(n)
        clearance = []
        speed = []
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if m.body_rootid[b] != body.id:
                continue
            speed.append(max(np.linalg.norm(d.cvel[b, 3:]), 0.01 * np.linalg.norm(d.cvel[b, :3])))
            rot = abs(d.geom_xmat[g].reshape(3, 3))
            ext = rot @ (
                m.geom_size[g]
                if m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX
                else [m.geom_size[g, 0]] * 2
                + [
                    m.geom_size[g, 1]
                    + (m.geom_size[g, 0] if m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE else 0)
                ]
            )
            xyz = d.geom_xpos[g] - [X, 0, 0.736]
            if d.geom_xpos[g, 2] < 0.736:
                clearance.append(-1)
            clearance.extend(0.075 - abs(xyz[:2]) - ext[:2])
            clearance.append(0.05 - xyz[2] - ext[2])
        margin.append(round(float(min(clearance) * 1000), 2))
        touch = contacts(m, d, n)
        if checks is not None:
            checks.append(
                dict(
                    tray="tray2" in touch,
                    released=not touch.intersection({"index", "thumb"}),
                    motion_mm_s=round(1000 * float(max(speed)), 4),
                )
            )
        placed.append(
            bool(
                "tray2" in touch
                and not touch.intersection({"index", "thumb"})
                and min(clearance) > 0
                and max(speed) < 0.005
            )
        )

    return margin, placed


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
        rows = [stats, run(31)[2], run(77)[2], run(curl=0.0)[2]]
        (ROOT / "coil.json").write_text(json.dumps(rows, indent=2))
        if (
            not all(row["success"] for row in rows[:3])
            or any(rows[-1]["placed"])
            or max(rows[-1]["lift_mm"]) > 1
        ):
            raise RuntimeError("Unexpected validation outcome")
