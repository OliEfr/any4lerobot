"""Select the Sawyer robot XML variant for the installed mujoco version.

The vendored robot.xml marks the head meshes inertia="shell" because mujoco>=3
rejects their near-zero volume — but the mesh `inertia` attribute only exists in
mujoco>=3.2, so older bindings (e.g. the libero_plus env's mujoco 2.3.2, which
computes legacy volume inertia and accepts the meshes as-is) need it stripped.
The stripped copy (robot_legacy.xml) is generated, not versioned.
"""

import os
from pathlib import Path

import mujoco

_VENDORED = Path(__file__).parent / "assets" / "sawyer" / "robot.xml"


def sawyer_xml_path() -> str:
    version = tuple(int(v) for v in mujoco.__version__.split(".")[:2])
    if version >= (3, 2):
        return str(_VENDORED)
    legacy = _VENDORED.with_name("robot_legacy.xml")
    content = _VENDORED.read_text().replace(' inertia="shell"', "")
    if not legacy.exists() or legacy.read_text() != content:
        tmp = legacy.with_name(f"robot_legacy.{os.getpid()}.tmp")
        tmp.write_text(content)
        tmp.replace(legacy)
    return str(legacy)
