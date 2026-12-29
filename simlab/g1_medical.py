"""Two-handed G1 workcell using the Inspire DFQ visuals and fingertip contact pads."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET

import g1_workbench as base
import mujoco as mj
import numpy as np
from inspire_assets import ROOT
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

SIDES = ("right", "left")
ITEMS = ("gauze", "dressing")
X = 0.487
SRC = 0.419
DROP = 0.06
HALF = np.array([0.024, 0.047, 0.020])


def vec(v):
    return " ".join(map(str, v))


def build(xml_only=False):
    root = base.scene(xml_only=True)
    asset = root.find("asset")
    w = root.find("worldbody")
    act = root.find("actuator")
    for a in list(act):
        if "_hand_" in a.get("joint", ""):
            act.remove(a)
    for mesh in list(asset.findall("mesh")):
        if "_hand_" in mesh.get("file", ""):
            asset.remove(mesh)
    urdf = ET.parse(ROOT / "g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf")
    for side in SIDES:
        wrist = w.find(f".//body[@name='{side}_wrist_yaw_link']")
        for e in list(wrist):
            if e.tag == "body" or "_palm_link" in e.get("mesh", ""):
                wrist.remove(e)
        wrist.find("inertial").attrib.update(
            pos=".02 0 0", mass=".095", diaginertia=".00008 .00008 .00006"
        )
        sideid = side[0].upper()
        links = {wrist.get("name"): wrist}
        for j in urdf.findall("joint"):
            name = j.find("child").get("link")
            if not name.startswith(sideid + "_"):
                continue
            o = j.find("origin")
            rot = Rotation.from_euler("xyz", np.fromstring(o.get("rpy"), sep=" "))
            body = ET.SubElement(
                links[j.find("parent").get("link")],
                "body",
                name=name,
                pos=o.get("xyz"),
                quat=vec(np.roll(rot.as_quat(), 1)),
            )
            links[name] = body
            link = urdf.find(f".//link[@name='{name}']")
            path = ROOT / link.find("visual/geometry/mesh").get("filename").split("/")[-1]
            ET.SubElement(asset, "mesh", name=name, file=str(path.resolve()))
            mass = link.find("inertial/mass").get("value")
            ET.SubElement(
                body,
                "geom",
                type="mesh",
                mesh=name,
                mass=mass,
                contype="0",
                conaffinity="0",
                rgba=".12 .15 .19 1" if "base" in name else ".8 .84 .86 1",
            )
            if j.get("type") != "fixed":
                limit = j.find("limit")
                ET.SubElement(
                    body,
                    "joint",
                    name=name,
                    axis=j.find("axis").get("xyz"),
                    range=limit.get("lower") + " " + limit.get("upper"),
                    armature=".0005",
                    damping=".06",
                    frictionloss=".001",
                )
                ET.SubElement(
                    act, "position", name=name, joint=name, kp="10", kv=".1", forcerange="-1 1"
                )
        # Thin compliant contact proxies on distal fingers, expressed in wrist frame at rest.
        for finger, x, z in [
            ("pinky", 0.239, -0.035),
            ("ring", 0.246, -0.014),
            ("middle", 0.248, 0.006),
            ("index", 0.244, 0.027),
        ]:
            link = links[sideid + "_" + finger + "_intermediate"]
            trans = np.eye(4)
            for key in ["hand_base_link", finger + "_proximal", finger + "_intermediate"]:
                node = links[sideid + "_" + key]
                A = np.eye(4)
                A[:3, :3] = Rotation.from_quat(
                    np.roll(np.fromstring(node.get("quat"), sep=" "), -1)
                ).as_matrix()
                A[:3, 3] = np.fromstring(node.get("pos"), sep=" ")
                trans = trans @ A
            for i in range(2):
                loc = np.linalg.inv(trans) @ np.array(
                    [x - 0.014 * i, 0.003 if side == "right" else -0.003, z, 1]
                )
                ET.SubElement(
                    link,
                    "geom",
                    name=side + finger + str(i),
                    type="sphere",
                    size=".009",
                    pos=vec(loc[:3]),
                    mass="0",
                    rgba=".1 .13 .17 1",
                    condim="4",
                    priority="2",
                    friction="2 .006 .001",
                    solref=".005 1",
                )

    def box(b, name, pos, size, col, **attrs):
        return ET.SubElement(
            b, "geom", type="box", name=name, pos=vec(pos), size=vec(size), rgba=col, **attrs
        )

    # Move the worktop and shorten its support legs by the same height.
    for geom in w.findall("geom"):
        if geom.get("size") == ".023 .023 .34":
            geom.set("size", ".023 .023 .31")
            pos = np.fromstring(geom.get("pos"), sep=" ")
            pos[2] = 0.31
            geom.set("pos", vec(pos))
        pos = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
        if pos[0] > 0.25 and pos[2] > 0.5 and geom.get("contype") != "0":
            pos[2] -= DROP
            geom.set("pos", vec(pos))
    for k, y in enumerate((-0.19, 0.19, 0)):
        bx = SRC if k < 2 else X
        a, b, h = (0.075, 0.075, 0.05) if k == 2 else (0.074, 0.083, 0.012)
        color = ".035 .57 .22 1" if k == 2 else ".32 .46 .60 1"
        box(w, f"tray{k}", [bx, y, 0.793 - DROP], [a + 0.006, b + 0.006, 0.003], color)
        for s in (-1, 1):
            box(
                w,
                f"end{k}{s}",
                [bx + s * (a + 0.003), y, 0.796 - DROP + h / 2],
                [0.003, b + 0.006, h / 2],
                color,
            )
            box(
                w,
                f"side{k}{s}",
                [bx, y + s * (b + 0.003), 0.796 - DROP + h / 2],
                [a, 0.003, h / 2],
                color,
            )
        if k == 2:
            continue
        n = ITEMS[k]
        obj = ET.SubElement(w, "body", name=n, pos=vec([bx, y, 0.8161 - DROP]))
        ET.SubElement(obj, "freejoint")
        box(
            obj,
            n,
            [0, 0, 0],
            HALF,
            ".94 .95 .97 1",
            mass=".055",
            friction="1 .005 .001",
            condim="4",
        )
        for i, sz in enumerate(
            ((0.014, 0.004, 0.0003), (0.004, 0.014, 0.0003), (0.024, 0.005, 0.0003))
        ):
            box(
                obj,
                n + str(i),
                [0, 0 if i < 2 else -0.033, 0.0203],
                sz,
                (".64 .13 .52 1", ".05 .36 .86 1")[k],
                mass="0",
                contype="0",
                conaffinity="0",
            )
    root.find("option").attrib.update(cone="elliptic", impratio="12", timestep=".002")
    if xml_only:
        return root
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


OFFSET = np.array([0.238, 0, -0.030])
ROT = Rotation.from_euler("y", 0.74).as_matrix()


def ik(m, d, side, pos, rot, indices, n=7):
    b = d.body(side)
    cols = m.jnt_dofadr[indices]
    addr = m.jnt_qposadr[indices]
    jac = np.empty((6, m.nv))
    for _ in range(n):
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_jacBody(m, d, jac[:3], jac[3:], b.id)
        err = np.r_[pos - b.xpos, Rotation.from_matrix(rot @ b.xmat.reshape(3, 3).T).as_rotvec()]
        J = jac[:, cols]
        J[3:] *= 0.14
        err[3:] *= 0.14
        drift = np.zeros(len(cols))
        if len(cols) == 7:
            drift[1] = 0.15 * ((-0.08 if side.startswith("right") else 0.08) - d.qpos[addr[1]])
        dq = drift + J.T @ np.linalg.solve(J @ J.T + 0.00015 * np.eye(6), err - J @ drift)
        d.qpos[addr] = np.clip(d.qpos[addr] + np.clip(dq, -0.23, 0.23), *m.jnt_range[indices].T)
    return err


def arm(m, d, k, goal, n=6):
    j = m.actuator_trnid[15 + 7 * k : 22 + 7 * k, 0]
    rot = Rotation.from_euler("z", d.joint("waist_yaw_joint").qpos[0]).as_matrix() @ ROT
    return ik(m, d, ("left", "right")[k] + "_wrist_yaw_link", goal - rot @ OFFSET, rot, j, n)


def walk(t):
    # Alternating swing trajectories, six steps and a closing step.
    step = 0.55
    u = t / step
    dx = 0.095
    x0 = -6 * dx
    feet = []
    for k in range(2):
        x = x0
        z = 0.036
        for i in range(k, 7, 2):
            f = np.clip(u - i, 0, 1)
            x += dx * (1 if i in (0, 6) else 2) * base.motion(f)
            z += 0.042 * np.sin(np.pi * f) ** 2
        feet.append(np.array([x, (1 - 2 * k) * 0.119, z]))
    x = sum(a[0] for a in feet) / 2
    return feet, np.array([x, -0.045 * np.sin(np.pi * u) if u < 7 else 0, 0.76])


def extent(body):
    return np.abs(body.xmat.reshape(3, 3)) @ HALF


def test(shift=0, assist=True):
    duration = 17
    samples = []
    peak = dict.fromkeys(ITEMS, 0.0)
    grips = dict.fromkeys(ITEMS, 0)
    released = set()
    minheight = 1.0
    swings = []
    last = ""
    peak_torque = 0.0
    m = build()
    d = mj.MjData(m)
    ref = mj.MjData(m)
    ids = m.actuator_trnid[:, 0]
    q = m.jnt_qposadr[ids]
    v = m.jnt_dofadr[ids]
    ref.qpos[q[:12]] = [-0.3, 0, 0, 0.6, -0.3, 0] * 2
    ref.qpos[q[15:29]] = [0.18, 0.25, 0, -0.8, 0, 0.25, 0, 0.18, -0.25, 0, -0.8, 0, 0.25, 0]
    rest = ref.qpos[q].copy()
    ref.qpos[q[15:29]] = [-1.1, -0.15, 0.2, 0.3, 0, 1.3, 0.3, -1.1, 0.15, -0.2, 0.3, 0, 1.3, -0.3]
    start = 4.4
    for i in range(round(duration / 0.002)):
        t = i * 0.002
        if i % 5 == 0:
            feet, anchor = walk(t)
            ref.qpos[:3] = anchor
            for k, side in enumerate(("left", "right")):
                ik(m, ref, side + "_ankle_roll_link", feet[k], np.eye(3), ids[6 * k : 6 * k + 6], 3)
            if i == 0:
                d.qpos[:] = ref.qpos
                d.qpos[q] = rest
                for index, item in enumerate(ITEMS):
                    d.qpos[m.jnt_qposadr[m.body(item).jntadr[0]] :][:2] += np.array(
                        [shift, shift * 0.5]
                    ) * (1 - 2 * index)
                d.qpos[0] += 0.043
                d.qpos[1] += 0.012
                mj.mj_forward(m, d)
            target = ref.qpos[q].copy()
            target[12:] = rest[12:]
            if t >= start:
                time = t - start
                a = min(int(time / 6), 1)
                u = time - 6 * a
                name = ITEMS[a]
                obj = d.body(name).xpos
                if 4.5 <= u < 4.85 and name not in released:
                    if (
                        np.all(np.abs(obj[:2] - [X, 0]) + extent(d.body(name))[:2] < 0.075)
                        and obj[2] > 0.802
                        and grips[name] > 0
                    ):
                        released.add(name)
                    else:
                        break
                y0 = [-0.19, 0.19][a]
                xf = X + [-0.034, 0.034][a]
                carry = base.motion((u - 2.85) / 1.35)
                lower = base.motion((u - 1) / 0.75)
                lift = base.motion((u - 2.15) / 0.7)
                release = base.motion((u - 4.5) / 0.35)
                retreat = base.motion((u - 4.95) / 0.85)
                close = base.motion((u - 1.75) / 0.4) - release
                gap = 0.070 - 0.021 * close + 0.024 * release
                xyz = np.array(
                    [
                        SRC + (xf - SRC) * carry,
                        y0 * (1 - carry),
                        0.915
                        - DROP
                        - 0.096 * lower
                        + 0.096 * lift
                        - 0.024 * base.motion((u - 4.2) / 0.3)
                        + 0.008 * release,
                    ]
                )
                if u < 2.1:
                    xyz[:2] = obj[:2]
                if 2.15 <= u < 4.5:
                    xyz += np.clip(0.26 * (xyz - obj), -0.004, 0.004)
                angle = np.arctan2(xyz[1], xyz[0])
                ref.qpos[:7] = d.qpos[:7]
                ref.qpos[q[12]] = angle
                for k in range(2):
                    arm(m, ref, k, xyz + [0, (1 - 2 * k) * gap, 0], 4)
                mix = base.motion(u / 0.95) - retreat
                target[12:29] = rest[12:29] + mix * (ref.qpos[q[12:29]] - rest[12:29])
                ref.qpos[:7] = [0, 0, 0.76, 1, 0, 0, 0]
        d.ctrl[:] = target
        d.ctrl[:29] += d.qfrc_bias[v[:29]] / 500
        d.qfrc_applied[3:6] = assist * (-d.qpos[4:7] * 1200 - d.qvel[3:6] * 70)
        mj.mj_step(m, d)
        peak_torque = max(peak_torque, float(np.linalg.norm(d.qfrc_applied[3:6])))
        minheight = min(minheight, float(d.qpos[2]))
        if i % 20 == 0:
            samples.append(d.qpos.copy())
        if i % 5 == 0:
            pairs = [(m.geom(a).name, m.geom(b).name) for a, b in d.contact.geom]
            for item in ITEMS:
                b = d.body(item)
                pads = [a if bname == item else bname for a, bname in pairs if item in (a, bname)]
                if all(any(p.startswith(side) for p in pads) for side in SIDES):
                    clearance = b.xpos[2] - extent(b)[2] - 0.736
                    peak[item] = max(float(clearance), peak[item])
                    if clearance > 0.05:
                        grips[item] += 1
            if t < 4:
                for s in SIDES:
                    if d.body(s + "_ankle_roll_link").xpos[2] > 0.05 and last != s:
                        swings.append(s)
                        last = s
        if d.qpos[2] < 0.6:
            break
    mj.mj_forward(m, d)
    report = dict(
        shift_mm=shift * 1000,
        steps=swings,
        forward_m=float(d.qpos[0] + 0.527),
        min_pelvis_m=minheight,
        assist_nm=peak_torque,
        items={},
    )
    for n in ITEMS:
        b = d.body(n)
        ex = extent(b)
        wall = 0.075 - np.abs(b.xpos[:2] - [X, 0]) - ex[:2]
        bounds = [*wall, b.xpos[2] - ex[2] - 0.736, 0.786 - b.xpos[2] - ex[2]]
        on_floor = any(
            set([m.geom(a).name, m.geom(b).name]) == {n, "tray2"} for a, b in d.contact.geom
        )
        ok = (
            min(bounds[:2]) >= 0
            and bounds[2] >= -0.0005
            and bounds[3] >= 0
            and on_floor
            and n in released
            and grips[n] >= 20
            and np.linalg.norm(b.cvel) < 0.01
        )
        report["items"][n] = dict(
            success=bool(ok),
            wall_mm=round(float(min(wall)) * 1000, 2),
            lift_mm=round(peak[n] * 1000, 2),
            grip_samples=grips[n],
            released=n in released,
            on_floor=on_floor,
            position=b.xpos.tolist(),
        )
    report["success"] = bool(
        len(swings) == 7
        and minheight > 0.70
        and d.time > 16.99
        and abs(d.qpos[0]) < 0.04
        and all(r["success"] for r in report["items"].values())
    )
    print("offset mm", shift * 1000, "assist", assist, "passed", report["success"], flush=True)
    return m, np.array(samples), report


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
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(ROOT / "round.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        for i in [35, 140, 165, 190, 224, 320, 350, 410] if preview else range(len(frames)):
            d.qpos[:] = frames[i]
            mj.mj_forward(m, d)
            t = i / 25
            cam.lookat[:] = (-0.02, 0, 0.68)
            cam.distance = 2.2
            cam.azimuth = 108 + t * 4
            cam.elevation = -12
            if 4.4 <= t < 7.35:
                cam.lookat[:] = (0.30, -0.06, 0.94)
                cam.distance = 1.22
                cam.azimuth = 122 + (t - 4) * 6
                cam.elevation = -22
            elif 7.35 <= t < 10.4:
                cam.lookat[:] = (0.46, -0.04, 0.78)
                cam.distance = 0.76
                cam.azimuth = 185
                cam.elevation = -58
            elif 10.4 <= t < 14.4:
                cam.lookat[:] = (0.32, 0.08, 0.91)
                cam.distance = 1.17
                cam.azimuth = 224 - (t - 10) * 5
                cam.elevation = -22
            elif t >= 14.4:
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
                    if t < 4.4
                    else "02    Pick gauze"
                    if t < 7.35
                    else "03    Place gauze"
                    if t < 10.4
                    else "04    Transfer dressing"
                    if t < 14.4
                    else "05    Release and verify"
                )
                layer.rounded_rectangle((24, 24, 407, 112), 14, fill=(10, 25, 42, 225))
                layer.text(
                    (45, 39),
                    "G1   /   INSPIRE DFQ     +     BALANCE ASSIST",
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
                proc.stdin.write(img.tobytes())
        if not preview:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("video failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    model, frames, stats = test()
    if not stats["success"]:
        raise RuntimeError("failed reference episode")
    if args.check:
        rows = [stats]
        for dx in [-0.003, 0.003, -0.006, 0.006]:
            rows.append(test(dx)[2])
        rows.append(test(assist=False)[2])
        (ROOT / "report.json").write_text(json.dumps(rows, indent=2))
        if not all(row["success"] for row in rows[:5]):
            raise RuntimeError("Perturbed placement failed")
    elif not args.smoke:
        render(model, frames, args.preview)
