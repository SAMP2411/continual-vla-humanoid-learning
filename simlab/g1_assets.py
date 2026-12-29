import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

REV = "0b8773ab17a2472e819ac366cd9f73d4df352435"
ROOT = Path(__file__).parent / "runs" / "unitree_g1"


def fetch(name):
    dest = ROOT / name
    if not dest.exists():
        url = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REV}/unitree_g1/{name}"
        with urlopen(url, timeout=90) as r:
            data = r.read()
        dest.write_bytes(data)
    return dest


if __name__ == "__main__":
    (ROOT / "assets").mkdir(parents=True, exist_ok=True)
    fetch("LICENSE")
    xml = ET.parse(fetch("g1_with_hands.xml"))
    files = {"assets/" + m.attrib["file"] for m in xml.findall(".//asset/mesh")}
    with ThreadPoolExecutor(5) as pool:
        print(len(list(pool.map(fetch, sorted(files)))), "G1 meshes")
