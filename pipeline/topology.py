"""Pipe tracing, connectivity graph, and text association for P&ID drawings."""

import math
import re
from typing import List, Dict, Any, Tuple, Optional, Set
from collections import defaultdict

# Layer names for pipe geometry
PRIMARY_PIPE_LAYERS = frozenset({"1-1PID主要物料管道"})
SECONDARY_PIPE_LAYERS = frozenset({"1-2PID辅物物料管道"})
PIPE_LAYERS = PRIMARY_PIPE_LAYERS | SECONDARY_PIPE_LAYERS

PIPE_TAG_RE = re.compile(
    r"^([A-Z]{2})-(\d+[A-Z]?)-(\d+)-([A-Z]\d[A-Z]{1,2}\d?[A-Z]?)(?:-([A-Z]*))?$"
)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _point_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _point_to_segment_distance(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> float:
    """Minimum distance from point (px,py) to line segment (ax,ay)-(bx,by)."""
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(px - proj_x, py - proj_y)


def compute_direction(dx: float, dy: float) -> str:
    """Return 'Left', 'Right', 'Top', or 'Bottom' from a direction vector."""
    if abs(dx) >= abs(dy):
        return "Right" if dx >= 0 else "Left"
    return "Top" if dy >= 0 else "Bottom"


# ---------------------------------------------------------------------------
# Endpoint extraction
# ---------------------------------------------------------------------------

def _extract_segment_endpoints(
    p: Dict[str, Any],
) -> List[Tuple[Tuple[float, float], Tuple[float, float], str]]:
    """Return list of (start, end, handle) segments from a LINE or LWPOLYLINE."""
    ptype = p["type"]
    handle = p["handle"]

    if ptype == "LINE":
        s = (p["start"][0], p["start"][1])
        e = (p["end"][0], p["end"][1])
        return [(s, e, handle)]

    if ptype == "LWPOLYLINE":
        pts = p["points"]
        if len(pts) < 2:
            return []
        segs = []
        for i in range(len(pts) - 1):
            s = (pts[i][0], pts[i][1])
            e = (pts[i + 1][0], pts[i + 1][1])
            segs.append((s, e, handle))
        if p.get("closed") and len(pts) > 2:
            s = (pts[-1][0], pts[-1][1])
            e = (pts[0][0], pts[0][1])
            segs.append((s, e, handle))
        return segs

    return []


# ---------------------------------------------------------------------------
# Spatial index for endpoints
# ---------------------------------------------------------------------------

def _grid_key(x: float, y: float, cell: float) -> Tuple[int, int]:
    return (int(math.floor(x / cell)), int(math.floor(y / cell)))


def _add_to_index(
    index: Dict[Tuple[int, int], List[Tuple[float, float, int]]],
    x: float, y: float, seg_idx: int, cell: float,
) -> None:
    key = _grid_key(x, y, cell)
    index[key].append((x, y, seg_idx))


def _query_nearby(
    index: Dict[Tuple[int, int], List[Tuple[float, float, int]]],
    x: float, y: float, tolerance: float, cell: float,
) -> List[int]:
    """Return segment indices whose indexed point is within tolerance."""
    result: List[int] = []
    cx, cy = _grid_key(x, y, cell)
    r = int(math.ceil(tolerance / cell))
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            for px, py, idx in index.get((cx + dx, cy + dy), []):
                if math.hypot(px - x, py - y) <= tolerance:
                    result.append(idx)
    return result


# ---------------------------------------------------------------------------
# Pipe run tracing
# ---------------------------------------------------------------------------

def trace_pipe_runs(
    primitives: List[Dict[str, Any]],
    tolerance: float = 0.5,
) -> List[Dict[str, Any]]:
    """Trace connected LINE/LWPOLYLINE chains on pipe layers into ordered runs.

    Returns list of pipe-run dicts:
      {
        "waypoints": [(x, y), ...],       # ordered
        "handles": [handle_str, ...],      # contributing DXF handles (unique)
        "layer": str,                      # originating layer name
        "line_type": "primary" | "secondary",
      }
    """
    # 1. Collect all segments on pipe layers
    segments: List[Tuple[Tuple[float, float], Tuple[float, float], str, str]] = []
    for p in primitives:
        layer = p.get("layer", "")
        if layer not in PIPE_LAYERS:
            continue
        for s, e, h in _extract_segment_endpoints(p):
            segments.append((s, e, h, layer))

    if not segments:
        return []

    cell = max(tolerance * 2, 1.0)

    # 2. Build endpoint index (both start and end of each segment)
    start_index: Dict[Tuple[int, int], List[Tuple[float, float, int]]] = defaultdict(list)
    end_index: Dict[Tuple[int, int], List[Tuple[float, float, int]]] = defaultdict(list)

    for i, (s, e, _h, _l) in enumerate(segments):
        _add_to_index(start_index, s[0], s[1], i, cell)
        _add_to_index(end_index, e[0], e[1], i, cell)

    # Combined index: map from any endpoint to segment indices
    all_index: Dict[Tuple[int, int], List[Tuple[float, float, int]]] = defaultdict(list)
    for i, (s, e, _h, _l) in enumerate(segments):
        _add_to_index(all_index, s[0], s[1], i, cell)
        _add_to_index(all_index, e[0], e[1], i, cell)

    # 3. Build adjacency: for each segment, find connected segments at each endpoint
    def _connected_at(pt: Tuple[float, float], exclude: int) -> List[int]:
        neighbours = _query_nearby(all_index, pt[0], pt[1], tolerance, cell)
        return [n for n in neighbours if n != exclude]

    # 4. Trace runs via DFS-like walk
    visited: Set[int] = set()
    runs: List[Dict[str, Any]] = []

    for seed in range(len(segments)):
        if seed in visited:
            continue
        visited.add(seed)

        s, e, h, layer = segments[seed]
        waypoints_forward: List[Tuple[float, float]] = [s, e]
        handles: Set[str] = {h}

        # Walk forward from end-point
        current_end = e
        while True:
            nbrs = _connected_at(current_end, -1)
            nbrs = [n for n in nbrs if n not in visited]
            if not nbrs:
                break
            # pick the first unvisited neighbour
            nxt = nbrs[0]
            visited.add(nxt)
            ns, ne, nh, _ = segments[nxt]
            handles.add(nh)
            # figure out which end connects
            if _point_distance(current_end, ns) <= tolerance:
                waypoints_forward.append(ne)
                current_end = ne
            else:
                waypoints_forward.append(ns)
                current_end = ns

        # Walk backward from start-point
        waypoints_backward: List[Tuple[float, float]] = []
        current_start = s
        while True:
            nbrs = _connected_at(current_start, -1)
            nbrs = [n for n in nbrs if n not in visited]
            if not nbrs:
                break
            nxt = nbrs[0]
            visited.add(nxt)
            ns, ne, nh, _ = segments[nxt]
            handles.add(nh)
            if _point_distance(current_start, ne) <= tolerance:
                waypoints_backward.append(ns)
                current_start = ns
            else:
                waypoints_backward.append(ne)
                current_start = ne

        # Combine: backward (reversed) + forward
        waypoints_backward.reverse()
        all_waypoints = waypoints_backward + waypoints_forward

        line_type = "primary" if layer in PRIMARY_PIPE_LAYERS else "secondary"

        runs.append({
            "waypoints": all_waypoints,
            "handles": sorted(handles),
            "layer": layer,
            "line_type": line_type,
        })

    return runs


# ---------------------------------------------------------------------------
# Pipe run merging
# ---------------------------------------------------------------------------

def merge_short_runs(
    runs: List[Dict[str, Any]],
    tolerance: float = 0.5,
) -> List[Dict[str, Any]]:
    """Merge pipe runs that share an endpoint into longer continuous runs.

    Repeatedly scans for pairs of runs whose start/end points are within
    *tolerance* and concatenates them, reducing over-segmentation.
    """
    merged = [dict(r, waypoints=list(r["waypoints"]), handles=list(r["handles"]))
              for r in runs if len(r["waypoints"]) >= 2]

    changed = True
    while changed:
        changed = False
        i = 0
        while i < len(merged):
            j = i + 1
            while j < len(merged):
                ri = merged[i]
                rj = merged[j]
                # Only merge runs on the same layer / line_type
                if ri["line_type"] != rj["line_type"]:
                    j += 1
                    continue

                si, ei = ri["waypoints"][0], ri["waypoints"][-1]
                sj, ej = rj["waypoints"][0], rj["waypoints"][-1]

                new_wps: Optional[List[Tuple[float, float]]] = None

                if _point_distance(ei, sj) <= tolerance:
                    # ri-end meets rj-start → ri + rj
                    new_wps = ri["waypoints"] + rj["waypoints"][1:]
                elif _point_distance(ei, ej) <= tolerance:
                    # ri-end meets rj-end → ri + reversed(rj)
                    new_wps = ri["waypoints"] + list(reversed(rj["waypoints"]))[1:]
                elif _point_distance(si, sj) <= tolerance:
                    # ri-start meets rj-start → reversed(rj) + ri
                    new_wps = list(reversed(rj["waypoints"])) + ri["waypoints"][1:]
                elif _point_distance(si, ej) <= tolerance:
                    # ri-start meets rj-end → rj + ri
                    new_wps = rj["waypoints"] + ri["waypoints"][1:]

                if new_wps is not None:
                    combined_handles = sorted(set(ri["handles"]) | set(rj["handles"]))
                    merged[i] = {
                        "waypoints": new_wps,
                        "handles": combined_handles,
                        "layer": ri["layer"],
                        "line_type": ri["line_type"],
                    }
                    merged.pop(j)
                    changed = True
                else:
                    j += 1
            i += 1

    return merged


# ---------------------------------------------------------------------------
# Entity / pipe proximity
# ---------------------------------------------------------------------------

def find_entity_on_pipe(
    pipe_waypoints: List[Tuple[float, float]],
    entity_center: Tuple[float, float],
    tolerance: float = 3.0,
) -> Optional[int]:
    """Return the waypoint index nearest to entity_center if within tolerance.

    Returns None if entity is not near the pipe.
    """
    best_dist = float("inf")
    best_idx: Optional[int] = None

    ex, ey = entity_center

    # Check distance to each segment
    for i in range(len(pipe_waypoints) - 1):
        ax, ay = pipe_waypoints[i]
        bx, by = pipe_waypoints[i + 1]
        d = _point_to_segment_distance(ex, ey, ax, ay, bx, by)
        if d < best_dist:
            best_dist = d
            best_idx = i

    if best_dist <= tolerance:
        return best_idx
    return None


def nearest_waypoint_index(
    pipe_waypoints: List[Tuple[float, float]],
    point: Tuple[float, float],
) -> int:
    """Return index of the waypoint closest to the given point."""
    best_dist = float("inf")
    best_idx = 0
    px, py = point
    for i, (wx, wy) in enumerate(pipe_waypoints):
        d = math.hypot(px - wx, py - wy)
        if d < best_dist:
            best_dist = d
            best_idx = i
    return best_idx


# ---------------------------------------------------------------------------
# Pipe tag parsing
# ---------------------------------------------------------------------------

def parse_pipe_tag(text: str) -> Optional[Dict[str, str]]:
    """Parse a pipe tag string like 'MR-033022-500-D5EL-CI'.

    Returns dict with keys: OperFluidCode, TagSequenceNo, NominalDiameter,
    PipingMaterialsClass, InsulPurpose.  Returns None if text doesn't match.
    """
    text = text.strip()
    m = PIPE_TAG_RE.match(text)
    if not m:
        return None
    return {
        "OperFluidCode": m.group(1),
        "TagSequenceNo": m.group(2),
        "NominalDiameter": m.group(3),
        "PipingMaterialsClass": m.group(4),
        "InsulPurpose": m.group(5) if m.group(5) is not None else "",
    }


# ---------------------------------------------------------------------------
# Text-to-pipe association
# ---------------------------------------------------------------------------

def associate_text_to_pipes(
    text_primitives: List[Dict[str, Any]],
    pipe_runs: List[Dict[str, Any]],
    max_distance: float = 30.0,
) -> Dict[int, List[Dict[str, Any]]]:
    """For each text primitive, find the nearest pipe run.

    Returns dict mapping pipe-run index → list of text primitive dicts
    that are associated with that pipe.
    """
    associations: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    for tp in text_primitives:
        tx, ty = tp["insert"][0], tp["insert"][1]
        best_run = -1
        best_dist = float("inf")

        for ri, run in enumerate(pipe_runs):
            wps = run["waypoints"]
            for i in range(len(wps) - 1):
                ax, ay = wps[i]
                bx, by = wps[i + 1]
                d = _point_to_segment_distance(tx, ty, ax, ay, bx, by)
                if d < best_dist:
                    best_dist = d
                    best_run = ri

        if best_run >= 0 and best_dist <= max_distance:
            associations[best_run].append(tp)

    return associations
