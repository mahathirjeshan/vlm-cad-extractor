"""Step 5: Assemble all entities into the target JSON schema."""

from typing import List, Dict, Any, Tuple, Optional
from pipeline import io, topology


def _make_base_entry(
    entity_id: int,
    sym: str,
    rotation: float,
    x: float,
    y: float,
    handles: List[str],
    priority: int = 1,
) -> Dict[str, Any]:
    return {
        "priority": priority,
        "id": entity_id,
        "sym": sym,
        "rotation": rotation,
        "scaleX": 1.0,
        "scaleY": 1.0,
        "color": 0,
        "x": round(x, 5) if x == x else "NaN",
        "y": round(y, 5) if y == y else "NaN",
        "CADIDList": [h.upper() for h in handles],
    }


def parse_pipe_tag_attributes(attributes: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Extract pipe tag components from attributes."""
    if not attributes:
        return {}
    return {
        "OperFluidCode": attributes.get("OperFluidCode", ""),
        "TagSequenceNo": attributes.get("TagSequenceNo", ""),
        "NominalDiameter": attributes.get("NominalDiameter", ""),
        "PipingMaterialsClass": attributes.get("PipingMaterialsClass", ""),
        "InsulPurpose": attributes.get("InsulPurpose", ""),
    }


def build_item_tag(attributes: Dict[str, str]) -> str:
    """Build ItemTag from pipe attributes."""
    parts = [
        attributes.get("OperFluidCode", ""),
        attributes.get("TagSequenceNo", ""),
        attributes.get("NominalDiameter", ""),
        attributes.get("PipingMaterialsClass", ""),
    ]
    insul = attributes.get("InsulPurpose", "")
    if insul:
        parts.append(insul)
    return "-".join(parts)


def build_pipe_entry(
    pipe_id: int,
    sym: str,
    waypoints: List[Tuple[float, float]],
    handles: List[str],
    extents: io.Extents,
    attributes: Optional[Dict[str, str]] = None,
    node_annotations: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a single pipe entry in the target schema."""
    entry: Dict[str, Any] = {}

    # Add pipe tag attributes
    attrs = parse_pipe_tag_attributes(attributes)
    for key, value in attrs.items():
        if value:
            entry[key] = value

    # Build ItemTag
    entry["ItemTag"] = build_item_tag(attrs)
    entry["priority"] = 1

    # Build nodes
    nodes = []
    annotations = node_annotations or {}
    for i, (wx, wy) in enumerate(waypoints):
        nx, ny = io.normalize_coord(wx, wy, extents)
        node: Dict[str, Any] = {}
        if i in annotations:
            node.update(annotations[i])
        node["x"] = round(nx, 5)
        node["y"] = round(ny, 5)
        nodes.append(node)

    entry["nodes"] = nodes
    entry["id"] = pipe_id
    entry["sym"] = sym
    entry["rotation"] = 0.0
    entry["scaleX"] = 1.0
    entry["scaleY"] = 1.0
    entry["color"] = 0
    entry["x"] = "NaN"
    entry["y"] = "NaN"
    entry["CADIDList"] = [h.upper() for h in handles]

    # Add Attributes section
    if attributes:
        entry["Attributes"] = dict(attributes)
        entry["CheckItemTag"] = build_item_tag(attributes)

    return entry


def build_pipe_component_entry(
    comp_id: int,
    entity: Dict[str, Any],
    extents: io.Extents,
    connected_pipes: List[int] = None,
    priority: int = 1,
) -> Dict[str, Any]:
    """Build a pipeComponent entry (valves, fittings)."""
    nx, ny = entity["normalized_center"]
    entry = _make_base_entry(
        comp_id, entity["sym_path"], entity.get("rotation", 0.0),
        nx, ny, entity.get("handles", []), priority,
    )
    
    # Add name and category
    entry["name"] = entity.get("name", "")
    entry["category"] = entity.get("category", "")
    
    # Add direction if available
    direction = entity.get("direction")
    if direction:
        entry["direction"] = direction
    
    # Add connected pipes
    if connected_pipes is not None:
        entry["connectedPipes"] = connected_pipes
    
    return entry


def build_equipment_entry(
    equip_id: int,
    entity: Dict[str, Any],
    extents: io.Extents,
    tag: str = "",
    nozzles: List[int] = None,
) -> Dict[str, Any]:
    """Build an equipment entry."""
    nx, ny = entity["normalized_center"]
    entry = _make_base_entry(
        equip_id, entity["sym_path"], entity.get("rotation", 0.0),
        nx, ny, entity.get("handles", []),
    )
    
    # Add name
    entry["name"] = entity.get("name", "")
    
    # Add ItemTag
    if tag:
        entry["ItemTag"] = tag
    
    # Add nozzles array
    if nozzles is not None:
        entry["nozzles"] = nozzles
    
    return entry


def build_nozzle_entry(
    nozzle_id: int,
    x_norm: float,
    y_norm: float,
    handles: List[str],
    equip_id: int,
    tag: str = "",
) -> Dict[str, Any]:
    """Build a nozzle entry."""
    entry: Dict[str, Any] = {
        "priority": 1,
        "id": nozzle_id,
        "rotation": 0.0,
        "scaleX": 1.0,
        "scaleY": 1.0,
        "color": 0,
        "x": round(x_norm, 5),
        "y": round(y_norm, 5),
        "CADIDList": [h.upper() for h in handles],
    }
    
    if tag:
        entry["ItemTag"] = tag
    
    # Reference to parent equipment
    entry["equipment"] = equip_id
    
    return entry


def build_opc_entry(
    opc_id: int,
    x_norm: float,
    y_norm: float,
    handles: List[str],
    direction: str = "",
    label: str = "",
) -> Dict[str, Any]:
    """Build an OPC (Off-Page Connector) entry."""
    entry: Dict[str, Any] = {
        "priority": 1,
        "id": opc_id,
        "rotation": 0.0,
        "scaleX": 1.0,
        "scaleY": 1.0,
        "color": 0,
        "x": round(x_norm, 5),
        "y": round(y_norm, 5),
        "CADIDList": [h.upper() for h in handles],
    }
    if direction:
        entry["direction"] = direction
    if label:
        entry["DrawingRef"] = label
    return entry


def build_instrument_entry(
    inst_id: int,
    entity: Dict[str, Any],
    extents: io.Extents,
    tag: str = "",
) -> Dict[str, Any]:
    """Build an instrument entry."""
    nx, ny = entity["normalized_center"]
    entry = _make_base_entry(
        inst_id, entity["sym_path"], entity.get("rotation", 0.0),
        nx, ny, entity.get("handles", []),
    )
    
    # Add name
    entry["name"] = entity.get("name", "")
    
    if tag:
        entry["ItemTag"] = tag
    
    return entry


def build_signal_entry(
    signal_id: int,
    entity: Dict[str, Any],
    extents: io.Extents,
) -> Dict[str, Any]:
    """Build a signal entry."""
    nx, ny = entity["normalized_center"]
    entry = _make_base_entry(
        signal_id, entity["sym_path"], entity.get("rotation", 0.0),
        nx, ny, entity.get("handles", []),
    )
    
    # Add name if available
    entry["name"] = entity.get("name", "")
    
    return entry


def build_text_entry(
    text_id: int,
    text: str,
    handles: List[str],
) -> Dict[str, Any]:
    """Build a Text entry."""
    return {
        "Text": text,
        "id": text_id,
        "rotation": 0.0,
        "scaleX": 0.0,
        "scaleY": 0.0,
        "color": 0,
        "x": "NaN",
        "y": "NaN",
        "CADIDList": [h.upper() for h in handles],
    }


def assemble_output(
    pipes: List[Dict[str, Any]],
    pipe_components: List[Dict[str, Any]],
    equipment: List[Dict[str, Any]],
    nozzles: List[Dict[str, Any]],
    instruments: List[Dict[str, Any]],
    signals: List[Dict[str, Any]],
    opcs: List[Dict[str, Any]],
    itemnotes: List[Dict[str, Any]],
    labels: List[Dict[str, Any]],
    unused_texts: List[Dict[str, Any]],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble all entities into the final output JSON structure."""
    output: Dict[str, Any] = {
        "pipe": pipes,
        "equipment": equipment,
        "pipeComponent": pipe_components,
        "OPC": opcs,
        "instrument": instruments,
        "nozzle": nozzles,
        "signal": signals,
        "itemnote": itemnotes,
        "label": labels,
        "UnUsedText": unused_texts,
    }

    output["projectNumber"] = metadata.get("projectNumber", "")
    output["drawingName"] = metadata.get("drawingName", "")
    output["plantGroupName"] = metadata.get("plantGroupName", "")
    output["area"] = metadata.get("area", "")

    output["propagate"] = metadata.get("propagate", {
        "pipe": "true",
        "pipePropAttr": "TagSequenceNo,OperFluidCode",
        "pipeComponent": "true",
        "signal": "true",
        "equipment": "true",
    })

    output["checkItemTag"] = metadata.get("checkItemTag", {
        "pipe": False,
        "pipeComponent": False,
        "signal": False,
        "equipment": True,
        "label": False,
        "nozzle": True,
        "instrument": True,
        "OPC": False,
    })

    output["cadFilePath"] = metadata.get("cadFilePath", "")

    return output
