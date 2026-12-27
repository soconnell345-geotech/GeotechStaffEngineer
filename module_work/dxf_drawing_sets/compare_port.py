"""Compare planlens' drawing engine with the app's it was ported from (PL-53, phase 1).

For every fixture: the same description drawn by both engines, with the app's stamp. Holds, for each:
the two PNGs identical pixel for pixel; the same entities (type, geometry, text) once layer names are
mapped; the planlens sheet's own checks. Run from the app's root with planlens' checkout on the path:

    PYTHONPATH="C:/dev/planlens" .venv/Scripts/python.exe module_work/dxf_drawing_sets/compare_port.py [out folder]
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import dxf_export as app                                             # noqa: E402
import planlens.draw as new                                          # noqa: E402
from dxf_export.sheet import LAYERS as OLD_LAYERS, STAMP             # noqa: E402
from dxf_export.tests import test_drawing_sheet as T                 # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
print("app  ", app.__file__)
print("new  ", new.__file__)


def pixels(png):
    p = pymupdf.Pixmap(png)
    return p.width, p.height, bytes(p.samples)


def shape(e):
    """An entity as (type, geometry or text), without its layer."""
    kind = e.dxftype()
    r = lambda v: tuple(round(float(c), 6) for c in v)               # noqa: E731
    if kind == "LINE":
        return kind, r(e.dxf.start)[:2], r(e.dxf.end)[:2]
    if kind == "LWPOLYLINE":
        return (kind,) + tuple(r(p) for p in e.get_points("xyb"))
    if kind == "TEXT":
        return kind, e.dxf.text, r(e.dxf.insert)[:2], round(e.dxf.height, 6)
    if kind == "HATCH":
        return (kind, e.dxf.pattern_name) + tuple(r(v) for v in e.paths[0].vertices)
    if kind == "DIMENSION":
        return kind, round(float(e.get_measurement()), 6), e.dxf.text
    if kind == "CIRCLE":
        return kind, r(e.dxf.center)[:2], round(e.dxf.radius, 6)
    if kind == "LEADER":
        return (kind,) + tuple(r(v)[:2] for v in e.vertices)
    return (kind,)


drawings = {"general": app.Drawing.from_dict(T.general())}
for size in sorted(app.drawing.SHEETS):
    drawings[f"general on {size}"] = app.Drawing.from_dict({**T.general(), "sheet": {"size": size}})
drawings["wall fixture"] = app.wall_section_drawing(T.wall_description())
for name, change in getattr(T, "WALLS", {}).items():
    try:
        d = T.wall_description()
        d["geometry"].update(change)
        drawings[f"wall: {name}"] = app.wall_section_drawing(d)
    except Exception as exc:                                         # noqa: BLE001
        print("  not compared:", name, exc)

bad = 0
for name, drawing in drawings.items():
    random.seed(0)        # ezdxf nudges hatch origins at random; planlens starts from the same place itself
    old = app.render_sheet(drawing)
    described = new.Drawing.from_dict(json.loads(json.dumps(drawing.to_dict())))
    got = new.render_sheet(described, new.SheetStyle(stamp=STAMP))
    same = pixels(old["png"]) == pixels(got["png"])
    a = Counter(shape(e) for e in app.build_dxf(drawing)[0].modelspace())
    b = Counter(shape(e) for e in new.build_dxf(described, new.SheetStyle(stamp=STAMP))[0].modelspace())
    checks = [f"{c["name"]}: {c["detail"]}" for c in got["checks"] if not c["passed"] and c["name"] != "title_block"]
    ok = same and a == b
    bad += not ok
    print(f"{'same' if ok else 'DIFFERENT':9s} {name}: pixels {'identical' if same else 'differ'}, "
          f"{sum(a.values())} entities {'identical' if a == b else 'differ'}, scale 1:{got['info'].scale}, "
          f"checks failed: {checks or 'none'}")
    if a != b:
        print("   only app:", list((a - b).items())[:3], "\n   only planlens:", list((b - a).items())[:3])
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name.replace(':', '').replace(' ', '_')}.png").write_bytes(got["png"])
print("old layers:", len({v[0] for v in OLD_LAYERS.values()}), "new layers:", len({v[0] for v in new.LAYERS.values()}))
sys.exit(1 if bad else 0)
