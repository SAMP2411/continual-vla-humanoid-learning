"""Slide a constrained block while balancing on free feet."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from standing import XML

STARTS = (0.20, 0.24, 0.28, 0.32)


def scene():
    root = ET.parse(XML).getroot()
    torso = root.find(".//body[@name='torso']")
    arm = torso.find("geom[@fromto='0 -.24 .42 0 -.24 -.1']")
    torso.remove(arm)
    torso.append(
        ET.fromstring("""
    <body name="arm" pos="0 -.24 .42">
      <joint name="shoulder" axis="0 -1 0" range="-.1 1.3"/>
      <geom name="pusher" fromto="0 0 0 0 0 -.52" mass="2"/>
    </body>""")
    )
    root.find("worldbody").append(
        ET.fromstring("""
    <body name="slider" pos="0 -.24 .91">
      <joint name="rail" type="slide" axis="1 0 0" damping="12"/>
      <geom name="block" type="box" size=".04 .07 .06" mass=".8" rgba=".9 .4 .1 1"/>
    </body>""")
    )
    ET.SubElement(
        root.find("actuator"),
        "position",
        joint="shoulder",
        name="reach",
        kp="120",
        kv="16",
        forcerange="-25 25",
    )
    return ET.tostring(root, encoding="unicode")


def trial(model, start, reach, sample=None):
    data = mj.MjData(model)
    data.joint("rail").qpos[0] = start
    pair = {model.geom(name).id for name in ("pusher", "block")}
    touched = False
    lowest = 1.0
    for step in range(300):
        # Ramp over one second, then hold still for one second.
        data.actuator("reach").ctrl[0] = reach * np.clip((step - 50) / 125, 0, 1)
        mj.mj_step(model, data, 4)
        touched |= any(set(c.geom) == pair and c.dist <= 0 for c in data.contact)
        if sample and step % 5 == 4:
            sample(data, bool(touched))
        lowest = min(lowest, float(data.qpos[2]))
    mj.mj_forward(model, data)
    if abs(data.time - 2.4) > 1e-8 or not np.isfinite(data.qpos).all():
        raise ValueError("Invalid trajectory")
    distance = float(data.joint("rail").qpos[0]) - start
    upright = lowest > 0.75 and data.body("torso").xmat[8] > np.cos(np.deg2rad(5))
    success = touched and distance >= 0.08 and upright and abs(data.joint("rail").qvel[0]) < 0.02
    return dict(
        start_m=start,
        distance_m=distance,
        contact=bool(touched),
        upright=bool(upright),
        success=bool(success),
    )


def evaluate(xml):
    model = mj.MjModel.from_xml_string(xml)
    return {
        name: [trial(model, start, angle) for start in STARTS]
        for name, angle in (("idle", 0), ("push", 0.85))
    }


if __name__ == "__main__":
    print(evaluate(scene()))
