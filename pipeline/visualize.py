"""Visualization module for reconstructing P&ID images from predicted JSON."""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as lines
from typing import Dict, Any, List, Tuple, Optional
import os

# Defined colors for different categories
COLORS = {
    "pipe": "blue",
    "pipeComponent": "red",
    "equipment": "green",
    "instrument": "orange",
    "nozzle": "purple",
    "OPC": "cyan",
    "signal": "magenta",
    "label": "black",
    "text": "gray"
}

def _parse_coord(val: Any) -> Optional[float]:
    """Parse a coordinate value that might be 'NaN' or a float."""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str) and val.lower() != "nan":
        try:
            return float(val)
        except ValueError:
            pass
    return None

def render_prediction(
    data: Dict[str, Any],
    output_path: str,
    bg_image_path: Optional[str] = None,
    dpi: int = 150
) -> None:
    """
    Render the predicted JSON data content back into an image.
    
    Args:
        data: The accepted JSON output format from Step 5.
        output_path: Where to save the reconstructed image.
        bg_image_path: Optional path to the original image to use as background.
    """
    # Get aspect ratio from data or use default
    # If pipes exist, use their extent to determine aspect ratio
    pipes = data.get("pipe", [])
    
    # Determine the drawing bounds from pipes
    if pipes and len(pipes) > 0:
        # Find min/max normalized coordinates across all pipes
        all_x = []
        all_y = []
        for pipe in pipes:
            for node in pipe.get("nodes", []):
                x = _parse_coord(node.get("x"))
                y = _parse_coord(node.get("y"))
                if x is not None and y is not None:
                    all_x.extend([x])
                    all_y.extend([y])
        
        if all_x and all_y:
            # Calculate aspect ratio from data extent
            x_range = max(all_x) - min(all_x) if all_x else 1.0
            y_range = max(all_y) - min(all_y) if all_y else 1.0
            aspect_ratio = x_range / y_range if y_range > 0 else 1.0
        else:
            aspect_ratio = 1.0
    else:
        aspect_ratio = 1.0
    
    # Create figure with appropriate aspect ratio
    fig, ax = plt.subplots(figsize=(12, 12 / aspect_ratio))
    
    # Setup canvas - use 0-1 normalized coordinates but match aspect ratio
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    # Invert Y to match image coordinates (0,0 at top-left) usually, 
    # but our pipeline normalization (0,0) might be bottom-left depending on DXF.
    # checking io.py: normalize_coord uses (val - min) / range. 
    # DXF usually has Y up. Images have Y down.
    # The visualization should likely match the normalized space (0-1).
    # We'll stick to standard cartesian for now, or match the background if provided.
    
    if bg_image_path and os.path.exists(bg_image_path):
        img = plt.imread(bg_image_path)
        # extents=[0, 1, 0, 1] maps the image to our normalized space
        # But wait, io.py normalize_coord maps extents to 0-1.
        # So (0,0) is bottom-left of the bounding box.
        ax.imshow(img, extent=[0, 1, 0, 1], origin='upper', alpha=0.3)
    else:
        ax.set_aspect('equal')
        ax.grid(True, which='both', linestyle='--', alpha=0.5)

    # 1. Draw Pipes
    # schema: "pipe": [ { "nodes": [{"x":.., "y":..}, ...], ... } ]
    for pipe in data.get("pipe", []):
        nodes = pipe.get("nodes", [])
        if len(nodes) < 2:
            continue
        
        xs = []
        ys = []
        for n in nodes:
            x, y = n.get("x"), n.get("y")
            if x is not None and y is not None:
                xs.append(float(x))
                ys.append(float(y))
        
        if xs:
            ax.plot(xs, ys, color=COLORS["pipe"], linewidth=2, alpha=0.7, label="Pipe" if "Pipe" not in ax.get_legend_handles_labels()[1] else "")
            
            # Draw nodes/waypoints
            ax.scatter(xs, ys, color=COLORS["pipe"], s=20, alpha=0.6)

    # 2. Draw Point Entities (Equipment, components, etc)
    # schema usually: { "x": float, "y": float, ... }
    
    def draw_point_entity(entity_list, category, marker='o', size=50):
        xs = []
        ys = []
        for ent in entity_list:
            # Some entities use "x"/"y" keys directly
            x = _parse_coord(ent.get("x"))
            y = _parse_coord(ent.get("y"))
            
            # If coordinates are NaN (e.g. for some metadata-only entities), skip
            if x is None or y is None:
                continue
                
            xs.append(x)
            ys.append(y)
            
            # Optional: Annotate with ID or tag
            tag = ent.get("ItemTag") or str(ent.get("id"))
            if tag:
                ax.text(x, y, tag, fontsize=6, color='black', alpha=0.8)

        if xs:
            ax.scatter(xs, ys, color=COLORS.get(category, 'black'), 
                       marker=marker, s=size, label=category.capitalize(), edgecolors='white')

    # Draw categories
    draw_point_entity(data.get("equipment", []), "equipment", marker='s', size=150)
    draw_point_entity(data.get("pipeComponent", []), "pipeComponent", marker='^', size=80)
    draw_point_entity(data.get("instrument", []), "instrument", marker='D', size=80)
    draw_point_entity(data.get("nozzle", []), "nozzle", marker='x', size=60)
    draw_point_entity(data.get("OPC", []), "OPC", marker='>', size=100)
    
    # 3. Draw Labels/Text
    # schema: { "x": .., "y": .., "Text": "..." } -> Wait, output.py sets x/y to "NaN" for labels!
    # Let's check output.py... 
    # build_label_entry: x="NaN", y="NaN". 
    # This means we CANNOT plot labels that don't have coordinates.
    # However, text_entries might have handles, we'd need to look up their position from the original primitives if we wanted to plot them.
    # Since we only have the JSON here, we can only plot what has coordinates.
    
    # Let's check what DOES have coordinates.
    # Equipment, Nozzles, OPCs, Instruments, Pipes have coordinates.
    # PipeComponents have coordinates.
    
    # 4. Legend and Title
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
    ax.set_title(f"Reconstructed P&ID Visualization\nProject: {data.get('projectNumber','?')} - Drawing: {data.get('drawingName','?')}")
    
    # Save
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi)
    plt.close(fig)
    print(f"  Visualization saved to {output_path}")

