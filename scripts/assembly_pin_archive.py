"""Keep the numbered project's assembly view, printer settings and plate placements."""

import json
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

WORK = Path(os.environ["LABEL_WORK"])
ARCHIVE = Path(os.environ["LABEL_NUMBERED"])
REPORT = Path(os.environ["LABEL_NUMBERED_REPORT"])
NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02",
      "p": "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"}
MAIN = "3D/3dmodel.model"
CONFIG = "Metadata/model_settings.config"
IDENTITY = np.eye(3).ravel()


def transform(str_value):
    raw = np.array(str_value.split(), float)
    if raw.shape != (12,) or not np.array_equal(raw[:9], IDENTITY):
        raise ValueError("The numbered assembly view must use the skill's translation-only transforms.")
    return raw[9:]


def entries(archive, rows):
    model = ET.fromstring(archive.read(MAIN))
    settings = ET.fromstring(archive.read(CONFIG))
    objects = model.findall("m:resources/m:object", NS)
    places = settings.findall("assemble/assemble_item")
    if model.get("unit") != "millimeter" or len(objects) != len(places) or len(places) != len(rows):
        raise ValueError("The 3MF does not match the numbered assembly report.")
    for row in rows:
        pid = row["id"]
        obj = model.find(f"m:resources/m:object[@id='{2*pid}']", NS)
        if obj is None or obj.get("name") != f"{pid:03d}-{row['machine']}":
            raise ValueError(f"The numbered 3MF does not match part {pid:03d}.")
        component = obj.findall("m:components/m:component", NS)
        if len(component) != 1:
            raise ValueError(f"Expected one mesh for part {pid:03d}.")
        part = component[0]
        if np.any(transform(part.get("transform", "1 0 0 0 1 0 0 0 1 0 0 0"))):
            raise ValueError(f"Unsupported component offset on part {pid:03d}.")
        path = part.get(f"{{{NS['p']}}}path").lstrip("/")
        data = archive.read(path)
        body = ET.fromstring(data)
        mesh = body.find(f"m:resources/m:object[@id='{part.get('objectid')}']/m:mesh", NS)
        state = settings.find(f"assemble/assemble_item[@object_id='{2*pid}']")
        anchor = transform(state.get("transform"))
        yield row, path, data, mesh, anchor


def extract(archive):
    rows = json.loads(REPORT.read_text(encoding="utf-8"))
    split = json.loads(Path(os.environ["LABEL_REPORT"]).read_text(encoding="utf-8"))["parts"]
    if len(split) != len(rows) or any("dowel_holes" in r for r in rows):
        raise ValueError("Supply a matching numbered report from before dowel drilling.")
    for (row, path, _, mesh, anchor), source in zip(entries(archive, rows), split, strict=True):
        pid = row["id"]
        if any(row[k] != source[k] for k in ("id", "lo", "hi", "shift", "faces", "machine")):
            raise ValueError(f"Split and numbering reports disagree on part {pid:03d}.")
        v = np.array([[float(p.get(k)) for k in "xyz"] for p in mesh.findall("m:vertices/m:vertex", NS)],
                     dtype=np.float32)
        f = np.array([[int(t.get(k)) for k in ("v1", "v2", "v3")]
                      for t in mesh.findall("m:triangles/m:triangle", NS)], dtype=np.int32)
        if len(f) != row["new_faces"] or not np.allclose(
                np.array([v.min(0), v.max(0)]) + anchor,
                [row["exported_lo"], row["exported_hi"]], atol=.001, rtol=0):
            raise ValueError(f"Numbered mesh and report disagree in {path}.")
        np.savez_compressed(WORK / f"{pid:03d}.npz", vertices=v, triangles=f, anchor=anchor)
    (WORK / "labels.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def pack(archive):
    rows = json.loads((WORK / "labels.json").read_text(encoding="utf-8"))
    config = ET.fromstring(archive.read(CONFIG))
    changed = {}
    for row, path, raw, _, _ in entries(archive, rows):
        pid = row["id"]
        if not row["dowel_holes"]:
            continue
        with np.load(WORK / f"{pid:03d}.npz") as part:
            v, f = part["vertices"], part["triangles"]
        verts = "".join(f'<vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>\n' for x, y, z in v)
        faces = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in f)
        body = f"<mesh><vertices>\n{verts}</vertices><triangles>\n{faces}</triangles></mesh>".encode()
        changed[path], count = re.subn(rb"<mesh>.*?</mesh>", lambda _: body, raw, flags=re.S)
        assert count == 1
        metadata = config.find(f"object[@id='{2*pid}']/metadata[@face_count]")
        metadata.set("face_count", str(len(f)))
    changed[CONFIG] = ET.tostring(config, encoding="utf-8", xml_declaration=True)
    output = WORK / "assembly.3mf"
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=4) as out:
        for name in archive.namelist():
            out.writestr(name, changed[name] if name in changed else archive.read(name))
    with ZipFile(output) as out:
        assert out.testzip() is None and out.read(MAIN) == archive.read(MAIN)
        for row, _, _, mesh, _ in entries(out, rows):
            assert len(mesh.findall("m:triangles/m:triangle", NS)) == row["new_faces"]


with ZipFile(ARCHIVE) as source:
    action = {"extract": extract, "pack": pack}[os.environ["LABEL_PIN_ARCHIVE_MODE"]]
    action(source)

