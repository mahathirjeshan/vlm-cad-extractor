"""Step 4: Precise coordinate extraction and entity-to-primitive matching."""

import math
from typing import List, Dict, Any, Tuple, Optional
from pipeline import io, cluster, topology
from pipeline.legend import get_sym_path


def map_vlm_bbox_to_cad(
    bbox: List[float],
    extents: io.Extents,
) -> Tuple[float, float, float, float]:
    """Convert VLM bbox [ymin, xmin, ymax, xmax] (0-1000) to CAD (xmin, ymin, xmax, ymax).

    Note: VLM image y=0 is top, CAD y increases upward. We invert y.
    """
    ymin_n, xmin_n, ymax_n, xmax_n = bbox
    nx_min = xmin_n / 1000.0
    nx_max = xmax_n / 1000.0
    ny_min = 1.0 - ymax_n / 1000.0
    ny_max = 1.0 - ymin_n / 1000.0

    cad_x0, cad_y0 = io.denormalize_coord(nx_min, ny_min, extents)
    cad_x1, cad_y1 = io.denormalize_coord(nx_max, ny_max, extents)
    return (min(cad_x0, cad_x1), min(cad_y0, cad_y1),
            max(cad_x0, cad_x1), max(cad_y0, cad_y1))


def extract_entities_from_detections(
    detections: List[Dict[str, Any]],
    primitives: List[Dict[str, Any]],
    extents: io.Extents,
    margin_factor: float = 0.3,
) -> List[Dict[str, Any]]:
    """For each VLM detection, find matching primitives in the CAD data.

    Returns enriched entity dicts with:
      name, category, sym_path, direction,
      cad_center (x, y), cad_bbox, primitives, handles,
      normalized_center (nx, ny), rotation, confidence
    """
    entities: List[Dict[str, Any]] = []

    for det in detections:
        name = det.get("name", "unknown")
        category = det.get("category", "other")
        bbox = det.get("bbox")
        if not bbox or len(bbox) < 4:
            continue

        cad_bbox = map_vlm_bbox_to_cad(bbox, extents)
        x0, y0, x1, y1 = cad_bbox
        mx = (x1 - x0) * margin_factor
        my = (y1 - y0) * margin_factor

        region_prims = io.get_primitives_in_bbox(
            primitives,
            x0 - mx, y0 - my,
            x1 + mx, y1 + my,
        )

        if not region_prims:
            region_prims = io.get_primitives_in_bbox(
                primitives,
                x0 - mx * 3, y0 - my * 3,
                x1 + mx * 3, y1 + my * 3,
            )

        handles = sorted(set(p["handle"] for p in region_prims))

        if region_prims:
            centers = [io.primitive_center(p) for p in region_prims
                       if p["type"] not in ("TEXT", "MTEXT")]
            if centers:
                cx = sum(c[0] for c in centers) / len(centers)
                cy = sum(c[1] for c in centers) / len(centers)
            else:
                cx = (x0 + x1) / 2
                cy = (y0 + y1) / 2
        else:
            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2

        nx, ny = io.normalize_coord(cx, cy, extents)
        rotation = _estimate_rotation(region_prims)
        direction = det.get("direction")

        sym_path = get_sym_path(name, det.get("sym_path", ""))

        entities.append({
            "name": name,
            "category": category,
            "sym_path": sym_path,
            "direction": direction,
            "cad_center": (cx, cy),
            "cad_bbox": cad_bbox,
            "normalized_center": (round(nx, 5), round(ny, 5)),
            "primitives": region_prims,
            "handles": handles,
            "rotation": rotation,
            "confidence": det.get("confidence", 1.0),
        })

    return entities


def _estimate_rotation(primitives: List[Dict[str, Any]]) -> float:
    """Estimate symbol rotation from its constituent lines."""
    for p in primitives:
        if p["type"] == "LINE":
            dx = p["end"][0] - p["start"][0]
            dy = p["end"][1] - p["start"][1]
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                angle = math.atan2(dy, dx)
                if angle < 0:
                    angle += 2 * math.pi
                snapped = round(angle / (math.pi / 2)) * (math.pi / 2)
                return round(snapped, 2)
    return 0.0


def match_entities_to_pipes(
    entities: List[Dict[str, Any]],
    pipe_runs: List[Dict[str, Any]],
    tolerance: float = 5.0,
) -> List[Tuple[int, int, int]]:
    """Match each entity to the nearest pipe run.

    Returns list of (entity_index, pipe_run_index, waypoint_index) tuples.
    """
    matches: List[Tuple[int, int, int]] = []
    for ei, ent in enumerate(entities):
        cx, cy = ent["cad_center"]
        best_run = -1
        best_wp = -1
        best_dist = float("inf")

        for ri, run in enumerate(pipe_runs):
            wps = run["waypoints"]
            wp_idx = topology.find_entity_on_pipe(wps, (cx, cy), tolerance)
            if wp_idx is not None:
                ax, ay = wps[wp_idx]
                d = math.hypot(cx - ax, cy - ay)
                if d < best_dist:
                    best_dist = d
                    best_run = ri
                    best_wp = wp_idx

        if best_run >= 0:
            matches.append((ei, best_run, best_wp))

    return matches
