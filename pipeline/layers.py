"""Layer-Based Entity Extraction for CAD Pipeline.

This module extracts entities from DXF layers based on semantic layer naming conventions.
Uses layer prefixes (e.g., "1-3PID*", "1-4PID*") to categorize and extract:
- Equipment (1-3PID*)
- Valves (1-4PID*)
- Instruments (1-5PID*)
- OPC (1-7PID*)
- Other (1-8PID*)
"""

import re
from typing import List, Dict, Any, Tuple, Optional

from pipeline import cluster, io, legend


# ---------------------------------------------------------------------------
# Layer Category Mapping
# ---------------------------------------------------------------------------

# Layer prefix patterns mapped to entity categories
# Uses regex prefix matching (e.g., "1-3PID" matches "1-3PID设备", "1-3PID-设备", etc.)
LAYER_CATEGORIES: Dict[str, str] = {
    "1-3PID": "equipment",      # Equipment layer
    "1-4PID": "pipeComponent",  # Valves layer (pipe components)
    "1-5PID": "instrument",     # Instruments layer
    "1-7PID": "OPC",            # OPC layer
    "1-8PID": "other",          # Other elements
}

# Additional category-specific layer keywords
LAYER_KEYWORDS: Dict[str, List[str]] = {
    "equipment": ["设备", "EQUIPMENT", "设备层"],
    "valve": ["阀", "VALVE", "阀门"],
    "instrument": ["仪", "INSTRUMENT", "仪表"],
    "OPC": ["OPC", "控制", "ROL"],
}


def get_layer_category(layer: str) -> Optional[str]:
    """Determine the category for a given layer name.
    
    Args:
        layer: The DXF layer name
        
    Returns:
        Category string if matched, None otherwise
    """
    for prefix, category in LAYER_CATEGORIES.items():
        if layer.startswith(prefix):
            return category
    
    # Also check for keyword matches
    layer_upper = layer.upper()
    for category, keywords in LAYER_KEYWORDS.items():
        for kw in keywords:
            if kw.upper() in layer_upper:
                return category
    
    return None


def extract_by_layer_pattern(
    primitives: List[Dict[str, Any]], 
    category: str
) -> List[Dict[str, Any]]:
    """Extract primitives matching the layer pattern for a given category.
    
    Args:
        primitives: List of all primitives from DXF
        category: Category to filter by (e.g., "equipment", "valve")
        
    Returns:
        Primitives from layers matching the category pattern
    """
    # Find the prefix for this category
    prefix = None
    for pfx, cat in LAYER_CATEGORIES.items():
        if cat == category:
            prefix = pfx
            break
    
    if not prefix:
        return []
    
    # Filter primitives by layer prefix
    result = []
    for p in primitives:
        layer = p.get("layer", "")
        if layer.startswith(prefix):
            result.append(p)
    
    return result


def _calculate_primitive_center(p: Dict[str, Any]) -> Tuple[float, float]:
    """Calculate geometric center of a primitive.
    
    Args:
        p: Primitive dictionary
        
    Returns:
        (x, y) center coordinates
    """
    return io.primitive_center(p)


def _find_text_near_primitives(
    primitives: List[Dict[str, Any]],
    target_center: Tuple[float, float],
    max_distance: float = 50.0,
) -> List[Dict[str, Any]]:
    """Find text primitives near a given position.
    
    Args:
        primitives: All primitives to search
        target_center: Target (x, y) position
        max_distance: Maximum distance to search
        
    Returns:
        List of text primitives within range
    """
    text_prims = [p for p in primitives if p.get("type") in ("TEXT", "MTEXT")]
    results = []
    
    for tp in text_prims:
        center = _calculate_primitive_center(tp)
        distance = ((center[0] - target_center[0])**2 + 
                    (center[1] - target_center[1])**2)**0.5
        if distance <= max_distance:
            results.append(tp)
    
    return results


def _extract_equipment_tag(text: str) -> Optional[str]:
    """Extract equipment tag from text.
    
    Equipment tags typically follow patterns like:
    - E033006 (Equipment)
    - C033001 (Column)
    - P033001 (Pump)
    - T033001 (Tank)
    - HX033001 (Heat Exchanger)
    
    Args:
        text: Text string to parse
        
    Returns:
        Equipment tag if found, None otherwise
    """
    # Common equipment tag patterns
    patterns = [
        r'^([A-Z]{1,3}\d{6})$',  # E033006, C033001, P033001, etc.
        r'^([A-Z]{1,3}\d{6}[A-Z]?)$',  # With suffix
        r'([A-Z]{1,3}\d{6}[A-Z]?)',  # Embedded
    ]
    
    text = text.strip().upper()
    for pattern in patterns:
        match = re.match(pattern, text)
        if match:
            return match.group(1)
    
    return None


def _is_closed_polyline(p: Dict[str, Any]) -> bool:
    """Check if a primitive is a closed polyline.
    
    Args:
        p: Primitive dictionary
        
    Returns:
        True if closed polyline
    """
    return p.get("type") == "LWPOLYLINE" and p.get("closed", False)


def extract_equipment_from_layers(
    primitives: List[Dict[str, Any]],
    extents: io.Extents,
) -> List[Dict[str, Any]]:
    """Extract equipment entities from equipment layers (1-3PID*).
    
    Uses closed polylines as equipment boundaries and finds associated
    text labels (equipment tags like E033006, C033001).
    
    Args:
        primitives: All primitives from DXF
        extents: Drawing extents for coordinate normalization
        
    Returns:
        List of equipment entities with: name, category, sym_path, 
        cad_center, handles, primitives
    """
    # Get equipment layer primitives
    equip_prims = extract_by_layer_pattern(primitives, "equipment")
    
    if not equip_prims:
        return []
    
    entities: List[Dict[str, Any]] = []
    
    # Find closed polylines as equipment boundaries
    closed_polylines = [p for p in equip_prims if _is_closed_polyline(p)]
    
    for poly in closed_polylines:
        # Calculate center of the polyline
        center = _calculate_primitive_center(poly)
        
        # Find nearby text labels (equipment tags)
        nearby_text = _find_text_near_primitives(primitives, center, max_distance=100.0)
        
        # Try to extract equipment tag
        equip_tag = None
        for tp in nearby_text:
            text = tp.get("text", "")
            tag = _extract_equipment_tag(text)
            if tag:
                equip_tag = tag
                break
        
        # Determine equipment name from tag or use default
        if equip_tag:
            # Parse equipment type from tag prefix
            prefix = re.match(r'^([A-Z]+)', equip_tag)
            if prefix:
                prefix_str = prefix.group(1)
                if prefix_str == "E":
                    name = "Equipment"
                elif prefix_str == "C":
                    name = "Column"
                elif prefix_str == "P":
                    name = "Pump"
                elif prefix_str == "T":
                    name = "Tank"
                elif prefix_str in ("HX", "HE", "E"):
                    name = "Heat Exchanger"
                else:
                    name = "Equipment"
            else:
                name = "Equipment"
        else:
            name = "Equipment"
            equip_tag = "E_UNKNOWN"
        
        # Get sym_path for the equipment
        sym_path = legend.get_sym_path(name)
        
        # Collect all primitives in the equipment boundary
        # Use bounding box of the polyline
        bbox = io._primitive_bounds(poly)
        x0, y0, x1, y1 = bbox
        margin = 10.0
        
        region_prims = io.get_primitives_in_bbox(
            equip_prims,
            x0 - margin, y0 - margin,
            x1 + margin, y1 + margin,
        )
        
        # Include nearby text
        region_prims.extend(nearby_text)
        
        handles = sorted(set(p["handle"] for p in region_prims))
        
        # Normalize center coordinates
        nx, ny = io.normalize_coord(center[0], center[1], extents)
        
        entity = {
            "name": name,
            "category": "equipment",
            "sym_path": sym_path,
            "equipment_tag": equip_tag,
            "cad_center": center,
            "normalized_center": (round(nx, 5), round(ny, 5)),
            "cad_bbox": bbox,
            "primitives": region_prims,
            "handles": handles,
            "direction": None,
            "rotation": 0.0,
            "confidence": 0.9,
        }
        
        entities.append(entity)
    
    # Also handle non-closed polylines and other equipment elements
    other_equip = [p for p in equip_prims if not _is_closed_polyline(p)]
    processed_centers = [e["cad_center"] for e in entities]
    
    for p in other_equip:
        center = _calculate_primitive_center(p)
        
        # Skip if already covered by existing entity
        too_close = False
        for pc in processed_centers:
            dist = ((center[0] - pc[0])**2 + (center[1] - pc[1])**2)**0.5
            if dist < 20.0:
                too_close = True
                break
        
        if too_close:
            continue
        
        # Find nearby text
        nearby_text = _find_text_near_primitives(primitives, center, max_distance=80.0)
        
        equip_tag = None
        for tp in nearby_text:
            text = tp.get("text", "")
            tag = _extract_equipment_tag(text)
            if tag:
                equip_tag = tag
                break
        
        if not equip_tag:
            continue  # Skip elements without equipment tags
        
        name = "Equipment"
        prefix = re.match(r'^([A-Z]+)', equip_tag)
        if prefix:
            prefix_str = prefix.group(1)
            if prefix_str == "C":
                name = "Column"
            elif prefix_str == "P":
                name = "Pump"
            elif prefix_str == "T":
                name = "Tank"
        
        sym_path = legend.get_sym_path(name)
        
        # Get primitives in region
        margin = 30.0
        bbox = io._primitive_bounds(p)
        x0, y0, x1, y1 = bbox
        region_prims = io.get_primitives_in_bbox(
            equip_prims,
            x0 - margin, y0 - margin,
            x1 + margin, y1 + margin,
        )
        region_prims.extend(nearby_text)
        
        handles = sorted(set(pr["handle"] for pr in region_prims))
        nx, ny = io.normalize_coord(center[0], center[1], extents)
        
        entity = {
            "name": name,
            "category": "equipment",
            "sym_path": sym_path,
            "equipment_tag": equip_tag,
            "cad_center": center,
            "normalized_center": (round(nx, 5), round(ny, 5)),
            "cad_bbox": bbox,
            "primitives": region_prims,
            "handles": handles,
            "direction": None,
            "rotation": 0.0,
            "confidence": 0.8,
        }
        
        entities.append(entity)
    
    print(f"  Extracted {len(entities)} equipment entities from layers.")
    return entities


def _estimate_direction_from_primitives(
    primitives: List[Dict[str, Any]],
) -> Optional[str]:
    """Estimate flow direction from primitive geometry.
    
    Args:
        primitives: List of primitives forming a valve
        
    Returns:
        Direction string ("horizontal", "vertical", "unknown")
    """
    if not primitives:
        return "unknown"
    
    # Get bounds of all primitives
    min_x = float('inf')
    min_y = float('inf')
    max_x = float('-inf')
    max_y = float('-inf')
    
    for p in primitives:
        bbox = io._primitive_bounds(p)
        x0, y0, x1, y1 = bbox
        min_x = min(min_x, x0)
        min_y = min(min_y, y0)
        max_x = max(max_x, x1)
        max_y = max(max_y, y1)
    
    width = max_x - min_x
    height = max_y - min_y
    
    # Determine if more horizontal or vertical
    if width > height * 1.5:
        return "horizontal"
    elif height > width * 1.5:
        return "vertical"
    
    return "unknown"


def _infer_valve_type_from_primitives(
    primitives: List[Dict[str, Any]],
) -> str:
    """Infer valve type from primitive geometry.
    
    Args:
        primitives: List of primitives
        
    Returns:
        Valve type string
    """
    # Count primitive types
    has_circle = any(p.get("type") == "CIRCLE" for p in primitives)
    has_arc = any(p.get("type") == "ARC" for p in primitives)
    has_line = any(p.get("type") == "LINE" for p in primitives)
    line_count = sum(1 for p in primitives if p.get("type") == "LINE")
    
    if has_circle:
        return "Globe Valve"
    elif has_arc:
        return "Check Valve"
    elif line_count >= 4:
        return "Gate Valve"
    elif line_count >= 2:
        return "Ball Valve"
    
    return "Valve"


def extract_valves_from_layers(
    primitives: List[Dict[str, Any]],
    extents: io.Extents,
    eps: float = 15.0,
    min_samples: int = 2,
) -> List[Dict[str, Any]]:
    """Extract valve entities from valve layers (1-4PID*).
    
    Clusters primitives using DBSCAN to group into discrete valve symbols.
    
    Args:
        primitives: All primitives from DXF
        extents: Drawing extents for coordinate normalization
        eps: DBSCAN epsilon (maximum distance between samples)
        min_samples: DBSCAN minimum samples for core point
        
    Returns:
        List of valve entities with: name, category, sym_path, 
        cad_center, handles, primitives, direction
    """
    # Get valve layer primitives
    valve_prims = extract_by_layer_pattern(primitives, "pipeComponent")
    
    if not valve_prims:
        return []
    
    # Filter to geometric primitives (exclude text for clustering)
    geo_prims = [p for p in valve_prims if p.get("type") != "TEXT" 
                 and p.get("type") != "MTEXT"]
    
    if not geo_prims:
        return []
    
    # Cluster primitives using DBSCAN
    clusters = cluster.cluster_primitives(geo_prims, eps=eps, min_samples=min_samples)
    
    entities: List[Dict[str, Any]] = []
    
    for cluster_id, cluster_prims in clusters.items():
        if cluster_id == -1:  # Skip noise
            continue
        
        if len(cluster_prims) < 2:  # Skip single primitives
            continue
        
        # Calculate cluster center
        centers = [_calculate_primitive_center(p) for p in cluster_prims]
        cx = sum(c[0] for c in centers) / len(centers)
        cy = sum(c[1] for c in centers) / len(centers)
        cluster_center = (cx, cy)
        
        # Find nearby text labels
        nearby_text = _find_text_near_primitives(primitives, cluster_center, max_distance=50.0)
        
        # Try to infer valve name from nearby text or geometry
        valve_name = None
        for tp in nearby_text:
            text = tp.get("text", "").upper()
            # Common valve tag patterns
            if "阀" in text or "VALVE" in text or "V" in text[:2]:
                # Check for specific valve types
                if "止回" in text or "CHECK" in text:
                    valve_name = "Check Valve"
                elif "球" in text or "BALL" in text:
                    valve_name = "Ball Valve"
                elif "闸" in text or "GATE" in text:
                    valve_name = "Gate Valve"
                elif "蝶" in text or "BUTTERFLY" in text:
                    valve_name = "Butterfly Valve"
                elif "安" in text or "安全" in text or "SAFETY" in text:
                    valve_name = "Safety Valve"
                elif "控" in text or "CONTROL" in text:
                    valve_name = "Control Valve"
                break
        
        if not valve_name:
            valve_name = _infer_valve_type_from_primitives(cluster_prims)
        
        # Get sym_path
        sym_path = legend.get_sym_path(valve_name)
        
        # Estimate direction
        direction = _estimate_direction_from_primitives(cluster_prims)
        
        # Collect all primitives in cluster region
        bbox = io._primitive_bounds(cluster_prims[0])
        min_x, min_y, max_x, max_y = bbox
        
        for p in cluster_prims[1:]:
            pb = io._primitive_bounds(p)
            min_x = min(min_x, pb[0])
            min_y = min(min_y, pb[1])
            max_x = max(max_x, pb[2])
            max_y = max(max_y, pb[3])
        
        margin = 5.0
        region_prims = io.get_primitives_in_bbox(
            valve_prims,
            min_x - margin, min_y - margin,
            max_x + margin, max_y + margin,
        )
        
        # Add nearby text to region primitives
        for tp in nearby_text:
            if tp not in region_prims:
                region_prims.append(tp)
        
        handles = sorted(set(p["handle"] for p in region_prims))
        
        # Normalize center
        nx, ny = io.normalize_coord(cx, cy, extents)
        
        # Determine category
        category = "valve"
        if "CHECK" in valve_name.upper() or "止回" in valve_name:
            category = "check_valve"
        
        entity = {
            "name": valve_name,
            "category": category,
            "sym_path": sym_path,
            "cad_center": cluster_center,
            "normalized_center": (round(nx, 5), round(ny, 5)),
            "cad_bbox": (min_x, min_y, max_x, max_y),
            "primitives": region_prims,
            "handles": handles,
            "direction": direction,
            "rotation": 0.0,
            "confidence": 0.85,
        }
        
        entities.append(entity)
    
    print(f"  Extracted {len(entities)} valve entities from layers.")
    return entities


def extract_instruments_from_layers(
    primitives: List[Dict[str, Any]],
    extents: io.Extents,
) -> List[Dict[str, Any]]:
    """Extract instrument entities from instrument layers (1-5PID*).
    
    Args:
        primitives: All primitives from DXF
        extents: Drawing extents for coordinate normalization
        
    Returns:
        List of instrument entities
    """
    inst_prims = extract_by_layer_pattern(primitives, "instrument")
    
    if not inst_prims:
        return []
    
    entities: List[Dict[str, Any]] = []
    
    # Group by clusters
    geo_prims = [p for p in inst_prims if p.get("type") != "TEXT" 
                 and p.get("type") != "MTEXT"]
    
    if not geo_prims:
        return []
    
    clusters = cluster.cluster_primitives(geo_prims, eps=12.0, min_samples=1)
    
    for cluster_id, cluster_prims in clusters.items():
        if cluster_id == -1:
            continue
        
        centers = [_calculate_primitive_center(p) for p in cluster_prims]
        cx = sum(c[0] for c in centers) / len(centers)
        cy = sum(c[1] for c in centers) / len(centers)
        cluster_center = (cx, cy)
        
        # Find nearby text (instrument tags like PT-033001, TT-033001)
        nearby_text = _find_text_near_primitives(primitives, cluster_center, max_distance=40.0)
        
        inst_tag = None
        for tp in nearby_text:
            text = tp.get("text", "")
            # Instrument tag patterns
            match = re.search(r'([A-Z]{1,2}\d{6})', text.upper())
            if match:
                inst_tag = match.group(1)
                break
        
        name = "Instrument"
        if inst_tag:
            prefix = inst_tag[:2] if len(inst_tag) >= 2 else inst_tag
            if prefix in ("PT", "PI", "PD"):
                name = "Pressure Transmitter"
            elif prefix in ("TT", "TI", "TD"):
                name = "Temperature Transmitter"
            elif prefix in ("FT", "FI", "FD"):
                name = "Flow Transmitter"
            elif prefix in ("LT", "LI", "LD"):
                name = "Level Transmitter"
        
        sym_path = legend.get_sym_path(name)
        
        # Get region primitives
        bbox = io._primitive_bounds(cluster_prims[0])
        min_x, min_y, max_x, max_y = bbox
        
        for p in cluster_prims[1:]:
            pb = io._primitive_bounds(p)
            min_x = min(min_x, pb[0])
            min_y = min(min_y, pb[1])
            max_x = max(max_x, pb[2])
            max_y = max(max_y, pb[3])
        
        margin = 5.0
        region_prims = io.get_primitives_in_bbox(
            inst_prims,
            min_x - margin, min_y - margin,
            max_x + margin, max_y + margin,
        )
        
        handles = sorted(set(p["handle"] for p in region_prims))
        nx, ny = io.normalize_coord(cx, cy, extents)
        
        entity = {
            "name": name,
            "category": "instrument",
            "sym_path": sym_path,
            "instrument_tag": inst_tag,
            "cad_center": cluster_center,
            "normalized_center": (round(nx, 5), round(ny, 5)),
            "cad_bbox": (min_x, min_y, max_x, max_y),
            "primitives": region_prims,
            "handles": handles,
            "direction": None,
            "rotation": 0.0,
            "confidence": 0.8,
        }
        
        entities.append(entity)
    
    print(f"  Extracted {len(entities)} instrument entities from layers.")
    return entities


def extract_opc_from_layers(
    primitives: List[Dict[str, Any]],
    extents: io.Extents,
) -> List[Dict[str, Any]]:
    """Extract OPC (Open Procedure Connection) entities from OPC layers (1-7PID*).
    
    Args:
        primitives: All primitives from DXF
        extents: Drawing extents for coordinate normalization
        
    Returns:
        List of OPC entities
    """
    opc_prims = extract_by_layer_pattern(primitives, "OPC")
    
    if not opc_prims:
        return []
    
    entities: List[Dict[str, Any]] = []
    
    # Group by clusters
    geo_prims = [p for p in opc_prims if p.get("type") != "TEXT" 
                 and p.get("type") != "MTEXT"]
    
    if not geo_prims:
        return []
    
    clusters = cluster.cluster_primitives(geo_prims, eps=10.0, min_samples=1)
    
    for cluster_id, cluster_prims in clusters.items():
        if cluster_id == -1:
            continue
        
        centers = [_calculate_primitive_center(p) for p in cluster_prims]
        cx = sum(c[0] for c in centers) / len(centers)
        cy = sum(c[1] for c in centers) / len(centers)
        cluster_center = (cx, cy)
        
        nearby_text = _find_text_near_primitives(primitives, cluster_center, max_distance=30.0)
        
        name = "OPC"
        if nearby_text:
            for tp in nearby_text:
                text = tp.get("text", "").upper()
                if "DCS" in text:
                    name = "DCS Connection"
                elif "PLC" in text:
                    name = "PLC Connection"
                break
        
        sym_path = legend.get_sym_path(name)
        
        # Get region primitives
        bbox = io._primitive_bounds(cluster_prims[0])
        min_x, min_y, max_x, max_y = bbox
        
        for p in cluster_prims[1:]:
            pb = io._primitive_bounds(p)
            min_x = min(min_x, pb[0])
            min_y = min(min_y, pb[1])
            max_x = max(max_x, pb[2])
            max_y = max(max_y, pb[3])
        
        margin = 5.0
        region_prims = io.get_primitives_in_bbox(
            opc_prims,
            min_x - margin, min_y - margin,
            max_x + margin, max_y + margin,
        )
        
        handles = sorted(set(p["handle"] for p in region_prims))
        nx, ny = io.normalize_coord(cx, cy, extents)
        
        entity = {
            "name": name,
            "category": "OPC",
            "sym_path": sym_path,
            "cad_center": cluster_center,
            "normalized_center": (round(nx, 5), round(ny, 5)),
            "cad_bbox": (min_x, min_y, max_x, max_y),
            "primitives": region_prims,
            "handles": handles,
            "direction": None,
            "rotation": 0.0,
            "confidence": 0.8,
        }
        
        entities.append(entity)
    
    print(f"  Extracted {len(entities)} OPC entities from layers.")
    return entities


def extract_all_from_layers(
    primitives: List[Dict[str, Any]],
    extents: io.Extents,
) -> List[Dict[str, Any]]:
    """Extract all entities from semantic layers.
    
    Convenience function that extracts equipment, valves, instruments,
    and OPC entities from their respective layers.
    
    Args:
        primitives: All primitives from DXF
        extents: Drawing extents for coordinate normalization
        
    Returns:
        Combined list of all extracted entities
    """
    all_entities: List[Dict[str, Any]] = []
    
    # Extract each category
    equipment = extract_equipment_from_layers(primitives, extents)
    valves = extract_valves_from_layers(primitives, extents)
    instruments = extract_instruments_from_layers(primitives, extents)
    opcs = extract_opc_from_layers(primitives, extents)
    
    all_entities.extend(equipment)
    all_entities.extend(valves)
    all_entities.extend(instruments)
    all_entities.extend(opcs)
    
    print(f"  Total entities extracted from layers: {len(all_entities)}")
    return all_entities


def get_layer_statistics(primitives: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Get statistics about layers in the primitives.
    
    Args:
        primitives: All primitives from DXF
        
    Returns:
        Dictionary with layer statistics
    """
    layer_counts: Dict[str, int] = {}
    category_counts: Dict[str, int] = {}
    
    for p in primitives:
        layer = p.get("layer", "UNKNOWN")
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        
        category = get_layer_category(layer)
        if category:
            category_counts[category] = category_counts.get(category, 0) + 1
    
    return {
        "total_primitives": len(primitives),
        "unique_layers": len(layer_counts),
        "layer_counts": layer_counts,
        "category_counts": category_counts,
    }
