"""Fetch the Unitree Inspire DFQ description and meshes at a fixed revision."""

import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).parent / "runs" / "medical"
REV = "aba18f45d1bc4398b9e78293c63f4e2e6c520b71"
BASE = f"https://raw.githubusercontent.com/unitreerobotics/unitree_ros/{REV}/"


def get(name):
    target = ROOT / Path(name).name
    if not target.exists():
        with urlopen(BASE + name, timeout=90) as response:
            data = response.read()
        target.write_bytes(data)
    return target


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    get("LICENSE")
    robot = ET.parse(get("robots/g1_description/g1_29dof_rev_1_0_with_inspire_hand_DFQ.urdf"))
    names = [
        "robots/g1_description/" + link.find("visual/geometry/mesh").get("filename")
        for link in robot.findall("link")
        if link.get("name").startswith(("L_", "R_"))
    ]
    with ThreadPoolExecutor(5) as pool:
        print(len(list(pool.map(get, names))), "Inspire hand meshes")
