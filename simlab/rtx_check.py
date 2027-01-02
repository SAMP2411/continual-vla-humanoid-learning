"""Read-only first check for Linux cloud images before downloading Isaac Sim."""

import re
import subprocess
import sys


def candidate(info):
    # Check extensions on the same physical device. Software Vulkan is insufficient.
    for block in re.split(r"(?m)^\s*GPU\d+:\s*$", info):
        name = re.search(r"(?m)^\s*deviceName\s*=\s*(.+)$", block)
        if (
            name
            and "NVIDIA" in name[1]
            and all(
                feature in block
                for feature in ("VK_KHR_acceleration_structure", "VK_KHR_ray_tracing_pipeline")
            )
        ):
            return name[1].strip()
    return None


def main():
    try:
        for command in [
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
            ["vulkaninfo"],
        ]:
            result = subprocess.run(command, capture_output=True, text=True, timeout=60, check=True)
            if command[0] == "nvidia-smi":
                print(result.stdout.strip())
    except (OSError, subprocess.SubprocessError) as err:
        sys.exit(f"Cannot verify graphics support: {err}")
    gpu = candidate(result.stdout)
    if not gpu:
        sys.exit("No NVIDIA Vulkan device advertising ray tracing. Check the image and driver.")
    print(gpu, "advertises ray tracing. Run NVIDIA's compatibility checker next.")


if __name__ == "__main__":
    main()
