import json
import math
import ezdxf
from typing import List, Dict, Any, Tuple
import os

BORDER_LAYERS = frozenset({"0", "CLOUD", "TEXT", "YICHUTU", "水印", "1版修改"})

def load_dxf(path: str) -> ezdxf.document.Drawing:
    if not os.path.exists(path):
        raise IOError(f"File not found: {path}")
    try:
        return ezdxf.readfile(path)
    except ezdxf.DXFStructureError as e:
        raise IOError(f"Invalid DXF file: {e}")

def extract_primitives(doc: ezdxf.document.Drawing) -> List[Dict[str, Any]]:
    msp = doc.modelspace()
    primitives = []

    for entity in msp:
        etype = entity.dxftype()
        handle = entity.dxf.handle
        layer = entity.dxf.get("layer", "0")
        data: Dict[str, Any] = {"type": etype, "handle": handle, "layer": layer}

        if etype == "LINE":
            data["start"] = list(entity.dxf.start)
            data["end"] = list(entity.dxf.end)
            primitives.append(data)

        elif etype == "CIRCLE":
            data["center"] = list(entity.dxf.center)
            data["radius"] = entity.dxf.radius
            primitives.append(data)

        elif etype == "ARC":
            data["center"] = list(entity.dxf.center)
            data["radius"] = entity.dxf.radius
            data["start_angle"] = entity.dxf.start_angle
            data["end_angle"] = entity.dxf.end_angle
            primitives.append(data)

        elif etype == "LWPOLYLINE":
            with entity.points() as pts:
                points = list(pts)
            data["points"] = points
            data["closed"] = entity.closed
            primitives.append(data)

        elif etype in ("TEXT", "MTEXT"):
            text = entity.dxf.text if etype == "TEXT" else entity.text
            insert = list(entity.dxf.insert) if entity.dxf.hasattr("insert") else [0.0, 0.0, 0.0]
            data["text"] = text
            data["insert"] = insert
            primitives.append(data)

        elif etype == "INSERT":
            data["block_name"] = entity.dxf.name
            data["insert"] = list(entity.dxf.insert)
            data["rotation"] = entity.dxf.get("rotation", 0.0)
            data["xscale"] = entity.dxf.get("xscale", 1.0)
            data["yscale"] = entity.dxf.get("yscale", 1.0)
            primitives.append(data)

    return primitives


# ---------------------------------------------------------------------------
# Drawing extents & coordinate helpers
# ---------------------------------------------------------------------------

def _primitive_bounds(p: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Return (xmin, ymin, xmax, ymax) for a single primitive."""
    ptype = p["type"]

    if ptype == "LINE":
        xs = [p["start"][0], p["end"][0]]
        ys = [p["start"][1], p["end"][1]]
        return min(xs), min(ys), max(xs), max(ys)

    if ptype == "CIRCLE":
        cx, cy = p["center"][0], p["center"][1]
        r = p["radius"]
        return cx - r, cy - r, cx + r, cy + r

    if ptype == "ARC":
        cx, cy = p["center"][0], p["center"][1]
        r = p["radius"]
        return cx - r, cy - r, cx + r, cy + r

    if ptype == "LWPOLYLINE":
        pts = p["points"]
        if not pts:
            return (0.0, 0.0, 0.0, 0.0)
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        return min(xs), min(ys), max(xs), max(ys)

    if ptype == "INSERT":
        ix, iy = p["insert"][0], p["insert"][1]
        return ix, iy, ix, iy

    # TEXT / MTEXT – skip for extents by default
    return (math.inf, math.inf, -math.inf, -math.inf)


def get_drawing_extents(
    primitives: List[Dict[str, Any]],
    exclude_layers: frozenset = BORDER_LAYERS,
) -> Tuple[float, float, float, float]:
    """Compute (xmin, ymin, xmax, ymax) from geometry, skipping text and border layers."""
    xmin = math.inf
    ymin = math.inf
    xmax = -math.inf
    ymax = -math.inf

    for p in primitives:
        if p.get("layer", "0") in exclude_layers:
            continue
        if p["type"] in ("TEXT", "MTEXT"):
            continue

        bx0, by0, bx1, by1 = _primitive_bounds(p)
        if bx0 < xmin:
            xmin = bx0
        if by0 < ymin:
            ymin = by0
        if bx1 > xmax:
            xmax = bx1
        if by1 > ymax:
            ymax = by1

    if xmin == math.inf:
        return (0.0, 0.0, 1.0, 1.0)
    return (xmin, ymin, xmax, ymax)


Extents = Tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)


def normalize_coord(x: float, y: float, extents: Extents) -> Tuple[float, float]:
    """Map CAD coordinates to 0-1 normalised range."""
    xmin, ymin, xmax, ymax = extents
    dx = xmax - xmin if xmax != xmin else 1.0
    dy = ymax - ymin if ymax != ymin else 1.0
    return ((x - xmin) / dx, (y - ymin) / dy)


def denormalize_coord(nx: float, ny: float, extents: Extents) -> Tuple[float, float]:
    """Map 0-1 normalised coordinates back to CAD space."""
    xmin, ymin, xmax, ymax = extents
    return (nx * (xmax - xmin) + xmin, ny * (ymax - ymin) + ymin)


# ---------------------------------------------------------------------------
# Spatial / layer queries
# ---------------------------------------------------------------------------

def primitive_center(p: Dict[str, Any]) -> Tuple[float, float]:
    """Quick centre point for any primitive type."""
    ptype = p["type"]
    if ptype == "LINE":
        return ((p["start"][0] + p["end"][0]) / 2,
                (p["start"][1] + p["end"][1]) / 2)
    if ptype in ("CIRCLE", "ARC"):
        return (p["center"][0], p["center"][1])
    if ptype in ("TEXT", "MTEXT"):
        return (p["insert"][0], p["insert"][1])
    if ptype == "LWPOLYLINE":
        pts = p["points"]
        if not pts:
            return (0.0, 0.0)
        return (sum(pt[0] for pt in pts) / len(pts),
                sum(pt[1] for pt in pts) / len(pts))
    if ptype == "INSERT":
        return (p["insert"][0], p["insert"][1])
    return (0.0, 0.0)


def get_primitives_by_layer(
    primitives: List[Dict[str, Any]],
    layer: str,
) -> List[Dict[str, Any]]:
    """Return all primitives on a given layer."""
    return [p for p in primitives if p.get("layer") == layer]


def get_primitives_in_bbox(
    primitives: List[Dict[str, Any]],
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> List[Dict[str, Any]]:
    """Return primitives whose centre falls inside the CAD-space bounding box."""
    results = []
    for p in primitives:
        cx, cy = primitive_center(p)
        if xmin <= cx <= xmax and ymin <= cy <= ymax:
            results.append(p)
    return results


# ---------------------------------------------------------------------------
# JSON persistence
# ---------------------------------------------------------------------------

def save_json(data: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
