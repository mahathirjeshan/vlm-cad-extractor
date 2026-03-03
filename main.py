"""AI-Driven CAD Export Pipeline — 6-Step Orchestrator."""

import argparse
import os
import re
from typing import Dict, Any, List, Tuple

from pipeline import io, render, ai, legend, topology, matching, output, verify, layers


# ---------------------------------------------------------------------------
# Step 1: Data Preprocessing
# ---------------------------------------------------------------------------

def preprocess(dxf_path: str, name: str) -> Dict[str, Any]:
    print(f"  [{name}] Loading {dxf_path}...")
    doc = io.load_dxf(dxf_path)

    print(f"  [{name}] Extracting primitives...")
    primitives = io.extract_primitives(doc)
    print(f"  [{name}] Extracted {len(primitives)} primitives.")

    extents = io.get_drawing_extents(primitives)
    print(f"  [{name}] Extents: x=[{extents[0]:.1f}, {extents[2]:.1f}] "
          f"y=[{extents[1]:.1f}, {extents[3]:.1f}]")

    temp_dir = os.path.join("data", "temp")
    os.makedirs(temp_dir, exist_ok=True)

    image_path = os.path.join(temp_dir, f"{name}.png")
    render.dxf_to_image(doc, image_path)
    print(f"  [{name}] Rendered image to {image_path}")

    json_path = os.path.join(temp_dir, f"{name}.json")
    io.save_json(primitives, json_path)
    print(f"  [{name}] Saved primitives JSON to {json_path}")

    return {
        "doc": doc,
        "primitives": primitives,
        "extents": extents,
        "image_path": image_path,
        "json_path": json_path,
    }


# ---------------------------------------------------------------------------
# Metadata extraction helpers
# ---------------------------------------------------------------------------

def _extract_metadata(text_prims: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Try to extract project metadata from text primitives."""
    meta: Dict[str, Any] = {
        "projectNumber": "",
        "drawingName": "",
        "plantGroupName": "",
        "area": "",
        "cadFilePath": "",
    }

    for tp in text_prims:
        text = tp.get("text", "").strip()
        if re.match(r"^\d{5}$", text):
            meta["projectNumber"] = text
        elif re.match(r"^\d{5}-\d{5}-[A-Z]-\d{3}$", text):
            meta["drawingName"] = text
        elif re.match(r"^\(\d{5}\)$", text):
            meta["plantGroupName"] = text.strip("()")
        elif re.match(r"^\d{2}$", text) and not meta["area"]:
            pass  # skip generic 2-digit

    # Try to find drawing name pattern
    for tp in text_prims:
        text = tp.get("text", "").strip()
        m = re.match(r"(\d{5}-\d{5}-[A-Z]-\d{3})", text)
        if m:
            meta["drawingName"] = m.group(1)
            parts = m.group(1).split("-")
            if len(parts) >= 3:
                meta["area"] = parts[1][:2]
                meta["plantGroupName"] = parts[1][2:]
            break

    return meta


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="AI-Driven CAD Export Pipeline (6-Step)")
    parser.add_argument("--drawing", required=True,
                        help="Path to main drawing DXF")
    parser.add_argument("--legend", required=True,
                        help="Path to legend DXF")
    parser.add_argument("--output", default="data/output/001_predicted.json",
                        help="Path to output JSON")
    parser.add_argument("--target", default="data/output/001_target.json",
                        help="Path to target JSON for comparison")
    parser.add_argument("--debug-vlm", action="store_true",
                        help="Enable VLM findings visualization after Step 3")
    parser.add_argument("--full", action="store_true",
                        help="Run full pipeline including topology and output generation")
    args = parser.parse_args()

    # ===== STEP 1: Data Preprocessing =====
    print("=" * 60)
    print("STEP 1: Data Preprocessing")
    print("=" * 60)

    main_data = preprocess(args.drawing, "main")
    legend_data = preprocess(args.legend, "legend")

    main_prims = main_data["primitives"]
    main_extents = main_data["extents"]
    legend_prims = legend_data["primitives"]
    legend_extents = legend_data["extents"]

    # ===== STEP 2: Legend Feature Extraction =====
    print("\n" + "=" * 60)
    print("STEP 2: Legend Feature Extraction")
    print("=" * 60)

    legend_features = legend.analyze_legend(
        legend_data["image_path"], legend_prims, legend_extents)
    print(f"  Legend library: {list(legend_features.keys())}")

    # ===== STEP 3: Coarse Localization =====
    print("\n" + "=" * 60)
    print("STEP 3: Coarse Localization in Main Drawing")
    print("=" * 60)

    vlm_client = ai.VLMClient()

    # 3a: Detect symbols (valves, fittings, equipment, instruments)
    symbol_detections = vlm_client.detect_symbols(
        main_data["image_path"], legend_features)
    print(f"  Symbol detections: {len(symbol_detections)}")
    # i need to print details of symbol detections to debug
    for det in symbol_detections:
        print(f"    - {det.get('category', 'unknown')} at {det.get('bbox', [])} "
              f"confidence={det.get('confidence', 0):.2f} "
              f"direction={det.get('direction', '')}")

    # 3b: Detect pipes, text labels, OPCs, equipment
    pipe_text_data = vlm_client.detect_pipes_and_text(main_data["image_path"])
    print(f"  Pipe/text data: {len(pipe_text_data.get('pipes', []))} pipes, "
          f"{len(pipe_text_data.get('pipe_tags', []))} tags, "
          f"{len(pipe_text_data.get('opcs', []))} OPCs")

    # 4a: Map VLM detections to precise CAD coordinates
    entities = matching.extract_entities_from_detections(
        symbol_detections, main_prims, main_extents)
    print(f"  Matched {len(entities)} entities to CAD primitives.")

    # 4b: Extract entities from semantic layers (fallback when VLM fails)
    layer_entities = layers.extract_all_from_layers(main_prims, main_extents)
    
    # Merge layer entities with VLM-detected entities (avoiding duplicates)
    existing_centers = {(e["cad_center"][0], e["cad_center"][1]) for e in entities}
    for le in layer_entities:
        le_center = le["cad_center"]
        # Check if this layer entity is close to an existing entity
        is_duplicate = False
        for ec in existing_centers:
            dist = ((le_center[0] - ec[0])**2 + (le_center[1] - ec[1])**2)**0.5
            if dist < 20.0:  # Within 20 units is considered duplicate
                is_duplicate = True
                break
        if not is_duplicate:
            entities.append(le)
    
    print(f"  After layer extraction: {len(entities)} total entities.")

    # Step 3d: Generate VLM findings visualization
    print("\n  Generating VLM findings visualization...")
    vlm_data = {
        'symbol_detections': symbol_detections,
        'pipe_detections': pipe_text_data,
        'equipment_detections': []
    }
    output_dir = os.path.join("data", "output")
    os.makedirs(output_dir, exist_ok=True)
    vlm_vis_path = os.path.join(output_dir, "vlm_findings.png")
    from pipeline import visualize
    visualize.render_vlm_findings(
        vlm_data,
        vlm_vis_path,
        bg_image_path=main_data["image_path"]
    )
    print(f"  VLM findings visualization saved to: {vlm_vis_path}")

    # If --full flag is not set, stop here after Step 3
    if not args.full:
        print("\n" + "=" * 60)
        print("Step 3 complete. VLM findings visualization saved to data/output/vlm_findings.png.")
        print("Use --full to run complete pipeline.")
        print("=" * 60)
        return

    # ===== STEP 4: Precise Coordinate Extraction =====
    print("\n" + "=" * 60)
    print("STEP 4: Precise Coordinate & Structured Information Extraction")
    print("=" * 60)

    # 4b: Trace pipe runs from actual DXF geometry
    raw_pipe_runs = topology.trace_pipe_runs(main_prims, tolerance=0.5)
    print(f"  Traced {len(raw_pipe_runs)} raw pipe runs from geometry.")

    # Merge short/consecutive pipe runs to reduce over-segmentation
    pipe_runs = topology.merge_short_runs(raw_pipe_runs, tolerance=0.5)
    print(f"  After merging: {len(pipe_runs)} pipe runs.")

    # 4c: Associate text labels with pipe runs
    text_prims = [p for p in main_prims if p["type"] in ("TEXT", "MTEXT")]
    text_assoc = topology.associate_text_to_pipes(text_prims, pipe_runs, max_distance=30.0)
    print(f"  Associated text to {len(text_assoc)} pipe runs.")

    # 4d: Parse pipe tags from associated text
    pipe_attributes: Dict[int, Dict[str, str]] = {}
    for run_idx, texts in text_assoc.items():
        for tp in texts:
            parsed = topology.parse_pipe_tag(tp.get("text", ""))
            if parsed:
                pipe_attributes[run_idx] = parsed
                break

    print(f"  Parsed pipe attributes for {len(pipe_attributes)} runs.")

    # 4e: Match entities to pipe runs
    entity_pipe_matches = matching.match_entities_to_pipes(
        entities, pipe_runs, tolerance=10.0)
    print(f"  Matched {len(entity_pipe_matches)} entities to pipe runs.")

    # ===== STEP 5: Output Assembly =====
    print("\n" + "=" * 60)
    print("STEP 5: Output JSON Assembly")
    print("=" * 60)

    # Categorize entities — filter by confidence to reduce over-detection
    MIN_CONFIDENCE = 0.5
    valves = [e for e in entities
              if e["category"] == "valve" and e.get("confidence", 1.0) >= MIN_CONFIDENCE]
    fittings = [e for e in entities
                if e["category"] in ("fitting", "reducer")
                and e.get("confidence", 1.0) >= MIN_CONFIDENCE]
    equip_entities = [e for e in entities if e["category"] == "equipment"]
    inst_entities = [e for e in entities if e["category"] == "instrument"]
    signal_entities = [e for e in entities if e["category"] == "signal"]
    opc_entities = [e for e in entities if e["category"] == "OPC"]
    nozzle_entities = [e for e in entities if e["category"] == "nozzle"]

    pipe_components_list = valves + fittings

    # Track component-to-pipe connections for connectedPipes field
    component_connected_pipes: Dict[int, List[int]] = {i: [] for i in range(len(pipe_components_list))}
    opc_connected_pipes: Dict[int, List[int]] = {i: [] for i in range(len(opc_entities))}
    nozzle_connected_pipes: Dict[int, List[int]] = {i: [] for i in range(len(nozzle_entities))}

    # Build pipe entries
    pipe_entries: List[Dict[str, Any]] = []
    for i, run in enumerate(pipe_runs):
        attrs = pipe_attributes.get(i)
        sym = ("Piping\\Routing\\Process Lines\\Primary Piping.sym"
               if run["line_type"] == "primary"
               else "Piping\\Routing\\Process Lines\\Secondary Piping.sym")

        node_annotations: Dict[int, Dict[str, Any]] = {}
        for ei, ri, wi in entity_pipe_matches:
            if ri == i:
                ent = entities[ei]
                ann: Dict[str, Any] = {}
                cat = ent["category"]
                if cat == "valve" or cat == "fitting" or cat == "reducer":
                    comp_idx = pipe_components_list.index(ent) if ent in pipe_components_list else -1
                    if comp_idx >= 0:
                        ann["pipeComponent"] = comp_idx
                        if ent.get("direction"):
                            ann["direction"] = ent["direction"]
                        ann["symbols"] = ent["sym_path"]
                        # Track this pipe connection
                        if i not in component_connected_pipes[comp_idx]:
                            component_connected_pipes[comp_idx].append(i)
                elif cat == "OPC":
                    opc_idx = opc_entities.index(ent) if ent in opc_entities else -1
                    if opc_idx >= 0:
                        ann["OPC"] = opc_idx
                        if ent.get("direction"):
                            ann["direction"] = ent["direction"]
                        # Track this pipe connection
                        if i not in opc_connected_pipes[opc_idx]:
                            opc_connected_pipes[opc_idx].append(i)
                elif cat == "nozzle":
                    noz_idx = nozzle_entities.index(ent) if ent in nozzle_entities else -1
                    if noz_idx >= 0:
                        ann["nozzle"] = noz_idx
                        # Track this pipe connection
                        if i not in nozzle_connected_pipes[noz_idx]:
                            nozzle_connected_pipes[noz_idx].append(i)
                elif cat == "equipment":
                    eq_idx = equip_entities.index(ent) if ent in equip_entities else -1
                    if eq_idx >= 0:
                        ann["ConnectToProcess"] = eq_idx

                if ann:
                    node_annotations[wi] = ann

        entry = output.build_pipe_entry(
            pipe_id=i,
            sym=sym,
            waypoints=run["waypoints"],
            handles=run["handles"],
            extents=main_extents,
            attributes=attrs,
            node_annotations=node_annotations,
        )
        pipe_entries.append(entry)

    print(f"  Built {len(pipe_entries)} pipe entries.")

    # Build pipe component entries with connected pipes
    pc_entries: List[Dict[str, Any]] = []
    for i, ent in enumerate(pipe_components_list):
        priority = 2 if ent["category"] == "valve" else 1
        connected_pipes = component_connected_pipes.get(i, [])
        entry = output.build_pipe_component_entry(i, ent, main_extents,
                                                   connected_pipes=connected_pipes,
                                                   priority=priority)
        pc_entries.append(entry)
    print(f"  Built {len(pc_entries)} pipe component entries.")

    # Build equipment entries with their nozzles
    equip_entries: List[Dict[str, Any]] = []
    vlm_equipment = pipe_text_data.get("equipment", [])

    # First pass: create equipment entries and track their indices
    equipment_nozzle_map: Dict[int, List[int]] = {}
    for i, ent in enumerate(equip_entities):
        tag = ""
        for ve in vlm_equipment:
            if ve.get("tag"):
                tag = ve["tag"]
                break
        # Find nozzles associated with this equipment (by proximity)
        equip_nozzles = []
        for ni, nent in enumerate(nozzle_entities):
            # Check if nozzle is close to this equipment
            ex, ey = ent["normalized_center"]
            nx, ny = nent["normalized_center"]
            dist = ((ex - nx) ** 2 + (ey - ny) ** 2) ** 0.5
            if dist < 0.15:  # Within 15% of drawing size
                equip_nozzles.append(ni)
        equipment_nozzle_map[i] = equip_nozzles
        entry = output.build_equipment_entry(i, ent, main_extents, tag=tag, nozzles=equip_nozzles)
        equip_entries.append(entry)
    print(f"  Built {len(equip_entries)} equipment entries.")

    # Build nozzle entries — from VLM-detected nozzle entities AND equipment nozzle data
    nozzle_entries: List[Dict[str, Any]] = []
    for i, ent in enumerate(nozzle_entities):
        nx, ny = ent["normalized_center"]
        # Find which equipment this nozzle belongs to
        equip_id = -1
        for eq_idx, eq_nozzles in equipment_nozzle_map.items():
            if i in eq_nozzles:
                equip_id = eq_idx
                break
        if equip_id == -1:
            equip_id = 0  # Default to first equipment if not found
        entry = output.build_nozzle_entry(i, nx, ny, ent.get("handles", []),
                                           equip_id=equip_id)
        nozzle_entries.append(entry)

    # Also extract nozzles from VLM equipment detection data
    for ve in vlm_equipment:
        nozzle_labels = ve.get("nozzles", [])
        eq_bbox = ve.get("bbox", [])
        if not nozzle_labels or not eq_bbox or len(eq_bbox) < 4:
            continue
        # Find which equipment entry this corresponds to
        equip_id = 0  # Default
        for ei, ee in enumerate(equip_entries):
            # Check bbox overlap
            ymin_n, xmin_n, ymax_n, xmax_n = eq_bbox
            ex, ey = ee.get("x", 0), ee.get("y", 0)
            nx_raw = ((xmin_n + xmax_n) / 2) / 1000.0
            ny_raw = 1.0 - ((ymin_n + ymax_n) / 2) / 1000.0
            if abs(ex - nx_raw) < 0.1 and abs(ey - ny_raw) < 0.1:
                equip_id = ei
                break
        for nlabel in nozzle_labels:
            noz_id = len(nozzle_entries)
            # Place nozzle at equipment bbox center as approximation
            ymin_n, xmin_n, ymax_n, xmax_n = eq_bbox
            nx_raw = ((xmin_n + xmax_n) / 2) / 1000.0
            ny_raw = 1.0 - ((ymin_n + ymax_n) / 2) / 1000.0
            entry = output.build_nozzle_entry(
                noz_id, nx_raw, ny_raw, [], equip_id=equip_id,
                tag=str(nlabel) if nlabel else "",
            )
            nozzle_entries.append(entry)

    print(f"  Built {len(nozzle_entries)} nozzle entries.")

    # Build OPC entries
    opc_entries: List[Dict[str, Any]] = []
    for i, ent in enumerate(opc_entities):
        nx, ny = ent["normalized_center"]
        direction = ent.get("direction", "")
        entry = output.build_opc_entry(i, nx, ny, ent.get("handles", []),
                                        direction=direction)
        opc_entries.append(entry)

    vlm_opcs = pipe_text_data.get("opcs", [])
    for vopc in vlm_opcs:
        pos = vopc.get("position", [0, 0])
        if len(pos) >= 2:
            nx_raw = pos[0] / 1000.0
            ny_raw = 1.0 - pos[1] / 1000.0
            already_exists = any(
                abs(o.get("x", 0) - nx_raw) < 0.02 and abs(o.get("y", 0) - ny_raw) < 0.02
                for o in opc_entries
            )
            if not already_exists:
                entry = output.build_opc_entry(
                    len(opc_entries), nx_raw, ny_raw, [],
                    direction=vopc.get("direction", ""),
                    label=vopc.get("label", ""),
                )
                opc_entries.append(entry)

    print(f"  Built {len(opc_entries)} OPC entries.")

    # Build instrument entries (from VLM detections)
    inst_entries: List[Dict[str, Any]] = []
    for i, ent in enumerate(inst_entities):
        entry = output.build_instrument_entry(i, ent, main_extents)
        inst_entries.append(entry)
    print(f"  Built {len(inst_entries)} instrument entries.")

    # Build signal entries
    signal_entries: List[Dict[str, Any]] = []
    for i, ent in enumerate(signal_entities):
        entry = output.build_signal_entry(i, ent, main_extents)
        signal_entries.append(entry)
    print(f"  Built {len(signal_entries)} signal entries.")

    # Build label entries from text prims matching pipe tag or equipment patterns
    _EQUIP_TAG_RE = re.compile(r"^[A-Z]\d{5,}[A-Z]?$")
    label_entries: List[Dict[str, Any]] = []
    label_handles_used: set = set()
    for tp in text_prims:
        text = tp.get("text", "").strip()
        handle = tp["handle"]
        if not text:
            continue
        if topology.PIPE_TAG_RE.match(text) or _EQUIP_TAG_RE.match(text):
            entry: Dict[str, Any] = {
                "Text": text,
                "id": len(label_entries),
                "rotation": 0.0,
                "scaleX": 0.0,
                "scaleY": 0.0,
                "color": 0,
                "x": "NaN",
                "y": "NaN",
                "CADIDList": [handle.upper()],
            }
            label_entries.append(entry)
            label_handles_used.add(handle)
    print(f"  Built {len(label_entries)} label entries.")

    # Build text entries from remaining text primitives (not used as labels)
    text_entries: List[Dict[str, Any]] = []
    for i, tp in enumerate(text_prims):
        text = tp.get("text", "").strip()
        handle = tp["handle"]
        if text and handle not in label_handles_used:
            entry = output.build_text_entry(i, text, [handle])
            text_entries.append(entry)
    print(f"  Built {len(text_entries)} unused text entries.")

    # Extract metadata
    metadata = _extract_metadata(text_prims)

    # Assemble final output
    output_data = output.assemble_output(
        pipes=pipe_entries,
        pipe_components=pc_entries,
        equipment=equip_entries,
        nozzles=nozzle_entries,
        instruments=inst_entries,
        signals=signal_entries,
        opcs=opc_entries,
        itemnotes=[],
        labels=label_entries,
        unused_texts=text_entries,
        metadata=metadata,
    )

    # Save
    io.save_json(output_data, args.output)
    print(f"\n  Output saved to {args.output}")

    # ===== STEP 6: Verification =====
    print("\n" + "=" * 60)
    print("STEP 6: Verification & Comparison")
    print("=" * 60)

    target_path = args.target if os.path.exists(args.target) else ""
    verify.print_verification_report(output_data, target_path)

    # 6b: Visual Reconstruction
    temp_dir = os.path.join("data", "temp")
    vis_output = os.path.join(temp_dir, f"reconstructed_{os.path.basename(args.output).replace('.json', '.png')}")
    print(f"\n  Reconstructing visual representation to {vis_output}...")

    # We use the original rendered image (from Step 1) as background for context
    bg_image = main_data["image_path"]
    
    # Import locally to avoid circulars if any (though pipeline.visualize is safe)
    from pipeline import visualize
    visualize.render_prediction(output_data, vis_output, bg_image_path=bg_image)

    print("Pipeline complete.")


if __name__ == "__main__":
    main()
