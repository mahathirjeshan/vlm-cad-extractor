from typing import List, Dict, Any, Tuple
from pipeline import ai, io

SYM_PATH_LOOKUP: Dict[str, str] = {
    "Globe Valve": "Piping\\Valves\\2 Way Common\\Globe Valve.sym",
    "Gate Valve": "Piping\\Valves\\2 Way Common\\Gate Valve.sym",
    "Ball Valve": "Piping\\Valves\\2 Way Common\\Ball Valve.sym",
    "Butterfly Valve": "Piping\\Valves\\2 Way Common\\Butterfly Valve.sym",
    "Check Valve": "Piping\\Valves\\Check Valves\\Check Valve.sym",
    "Control Valve": "Piping\\Valves\\2 Way Common\\Control Valve.sym",
    "Safety Valve": "Piping\\Valves\\Relief and Safety\\Safety Valve.sym",
    "Relief Valve": "Piping\\Valves\\Relief and Safety\\Relief Valve.sym",
    "Cap": "Piping\\Fittings\\End Components\\Cap(1).sym",
    "Blind Flange": "Piping\\Fittings\\End Components\\Blind Flange.sym",
    "Flange": "Piping\\Fittings\\Flanges\\Flange.sym",
    "Reducer": "Piping\\Fittings\\Reducers\\Reducer.sym",
    "Spectacle Blind": "Piping\\Fittings\\Spectacle Blanks and Spacers\\Blank Closed Spectacle.sym",
    "Blank Closed Spectacle": "Piping\\Fittings\\Spectacle Blanks and Spacers\\Blank Closed Spectacle.sym",
    "Spacer": "Piping\\Fittings\\Spectacle Blanks and Spacers\\Spacer.sym",
    "Heat Exchanger": "Equipment\\Heat Transfer\\Shell and Tube Heat Exchanger.sym",
    "Shell and Tube Heat Exchanger": "Equipment\\Heat Transfer\\Shell and Tube Heat Exchanger.sym",
    "Column": "Equipment\\Columns\\Column.sym",
    "Vessel": "Equipment\\Vessels\\Vessel.sym",
    "Pump": "Equipment\\Rotating\\Pump.sym",
    "Tank": "Equipment\\Storage\\Tank.sym",
    "Primary Piping": "Piping\\Routing\\Process Lines\\Primary Piping.sym",
    "Secondary Piping": "Piping\\Routing\\Process Lines\\Secondary Piping.sym",
}


def get_sym_path(name: str, vlm_sym_path: str = "") -> str:
    """Resolve a symbol name to a SmartPlant sym_path, using VLM suggestion or lookup."""
    if vlm_sym_path and "\\" in vlm_sym_path and vlm_sym_path.endswith(".sym"):
        return vlm_sym_path
    if name in SYM_PATH_LOOKUP:
        return SYM_PATH_LOOKUP[name]
    for key, path in SYM_PATH_LOOKUP.items():
        if key.lower() in name.lower() or name.lower() in key.lower():
            return path
    return f"Unknown\\{name}.sym"


def _vlm_bbox_to_cad(
    bbox: List[float], extents: io.Extents
) -> Tuple[float, float, float, float]:
    """Convert VLM bbox [ymin, xmin, ymax, xmax] (0-1000) to CAD (xmin, ymin, xmax, ymax).

    VLM image y=0 is top, CAD y increases upward — so we invert Y.
    """
    ymin_n, xmin_n, ymax_n, xmax_n = bbox
    nx_min = float(xmin_n) / 1000.0
    nx_max = float(xmax_n) / 1000.0
    ny_min = 1.0 - float(ymax_n) / 1000.0
    ny_max = 1.0 - float(ymin_n) / 1000.0
    cad_xmin, cad_ymin = io.denormalize_coord(nx_min, ny_min, extents)
    cad_xmax, cad_ymax = io.denormalize_coord(nx_max, ny_max, extents)
    x0 = min(cad_xmin, cad_xmax)
    y0 = min(cad_ymin, cad_ymax)
    x1 = max(cad_xmin, cad_xmax)
    y1 = max(cad_ymin, cad_ymax)
    return (x0, y0, x1, y1)


def analyze_legend(
    image_path: str,
    primitives: List[Dict[str, Any]],
    extents: io.Extents,
) -> Dict[str, Any]:
    """Analyze legend image and build a symbol library.

    Returns dict keyed by symbol name, each value containing:
      name, sym_path, category, geometric_description,
      bbox_normalized, bbox_cad, primitives, handles
    """
    vlm_client = ai.VLMClient()
    detections = vlm_client.analyze_legend_image(image_path)

    if not detections:
        print("  Warning: VLM returned 0 legend symbols.")
        return {}

    symbol_library: Dict[str, Any] = {}

    for det in detections:
        name = det.get("name", "unknown")
        bbox = det.get("bbox")
        if not bbox or len(bbox) < 4:
            print(f"  Skipping symbol '{name}': invalid bbox")
            continue

        sym_path = get_sym_path(name, det.get("sym_path", ""))
        category = det.get("category", "other")
        geo_desc = det.get("geometric_description", "")

        cad_bbox = _vlm_bbox_to_cad(bbox, extents)
        x0, y0, x1, y1 = cad_bbox
        margin_x = (x1 - x0) * 0.2
        margin_y = (y1 - y0) * 0.2
        region_prims = io.get_primitives_in_bbox(
            primitives,
            x0 - margin_x, y0 - margin_y,
            x1 + margin_x, y1 + margin_y,
        )
        handles = [p["handle"] for p in region_prims]

        symbol_library[name] = {
            "name": name,
            "sym_path": sym_path,
            "category": category,
            "geometric_description": geo_desc,
            "bbox_normalized": bbox,
            "bbox_cad": list(cad_bbox),
            "primitives": region_prims,
            "handles": handles,
        }

    print(f"  Built symbol library with {len(symbol_library)} entries.")
    return symbol_library
