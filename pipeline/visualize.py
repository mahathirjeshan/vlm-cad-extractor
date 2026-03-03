"""Visualization module for reconstructing P&ID images from predicted JSON."""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as lines
from typing import Dict, Any, List, Tuple, Optional
import os
import numpy as np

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

# VLM detection category colors (for render_vlm_findings)
VLM_CATEGORY_COLORS = {
    "valve": "#DC143C",      # Crimson red
    "fitting": "#FFD700",    # Gold yellow
    "equipment": "#228B22",  # Forest green
    "instrument": "#FF8C00", # Dark orange
    "OPC": "#00CED1",        # Dark cyan
    "nozzle": "#9370DB",     # Medium purple
    "reducer": "#FFD700",    # Same as fitting
    "other": "#808080"       # Gray
}

# Direction arrow mapping
DIRECTION_ARROWS = {
    "Left": (-1, 0),
    "Right": (1, 0),
    "Top": (0, 1),
    "Bottom": (0, -1),
    "Horizontal": (1, 0),
    "Vertical": (0, 1)
}

# =============================================================================
# Icon Mapping for P&ID Symbols
# =============================================================================

# Valve type to icon mapping
VALVE_ICONS = {
    # Globe Valve: Circle with cross inside
    'globe': {'shape': 'circle_cross', 'marker': 'o'},
    # Gate Valve: Two triangles pointing at each other
    'gate': {'shape': 'double_triangle', 'marker': None},
    # Ball Valve: Circle with diagonal line
    'ball': {'shape': 'circle_diagonal', 'marker': None},
    # Butterfly Valve: Diamond shape
    'butterfly': {'shape': 'diamond', 'marker': 'D'},
    # Check Valve: Triangle pointing in flow direction
    'check': {'shape': 'triangle', 'marker': '^'},
    # Generic Valve: Diamond with line through
    'valve': {'shape': 'diamond_line', 'marker': None},
}

# Equipment type to icon mapping
EQUIPMENT_ICONS = {
    # Vessel/Column: Rectangle
    'vessel': {'shape': 'rectangle', 'marker': 's'},
    'column': {'shape': 'rectangle', 'marker': 's'},
    'tank': {'shape': 'cylinder', 'marker': None},
    # Heat Exchanger: Two parallel lines
    'heat_exchanger': {'shape': 'parallel_lines', 'marker': None},
    'exchanger': {'shape': 'parallel_lines', 'marker': None},
    # Pump: Circle with triangle
    'pump': {'shape': 'circle_triangle', 'marker': None},
    # Default: Rectangle
    'default': {'shape': 'rectangle', 'marker': 's'},
}

# Fitting type to icon mapping
FITTING_ICONS = {
    # Tee: T-shape
    'tee': {'shape': 'tee', 'marker': None},
    # Elbow: L-shape
    'elbow': {'shape': 'elbow', 'marker': None},
    # Reducer: Trapezoid
    'reducer': {'shape': 'trapezoid', 'marker': None},
    # Flange: Two parallel short lines
    'flange': {'shape': 'double_line', 'marker': None},
    # Cap: Square
    'cap': {'shape': 'square', 'marker': 's'},
}

# Direction to rotation angle (degrees)
DIRECTION_ROTATION = {
    "Right": 0,
    "Left": 180,
    "Top": 90,
    "Bottom": -90,
    "Horizontal": 0,
    "Vertical": 90,
}


def get_icon_for_symbol(name: str, category: str, direction: Optional[str] = None) -> Dict[str, Any]:
    """
    Get icon configuration for a detected symbol.
    
    Args:
        name: Symbol name (e.g., 'Globe Valve', 'Heat Exchanger')
        category: Category ('valve', 'equipment', 'instrument', 'OPC', 'nozzle', 'fitting', 'other')
        direction: Optional direction string for rotation
        
    Returns:
        Dict with 'shape', 'marker', 'color', 'rotation', 'size_base'
    """
    name_lower = name.lower()
    category_lower = category.lower()
    
    # Default configuration
    config = {
        'shape': 'circle',
        'marker': 'o',
        'color': VLM_CATEGORY_COLORS.get(category, VLM_CATEGORY_COLORS['other']),
        'rotation': DIRECTION_ROTATION.get(direction, 0),
        'size_base': 100,
        'category': category_lower
    }
    
    # Determine icon based on category and name
    if category_lower == 'valve':
        config['color'] = VLM_CATEGORY_COLORS['valve']
        if 'globe' in name_lower:
            config['shape'] = 'circle_cross'
        elif 'gate' in name_lower:
            config['shape'] = 'double_triangle'
        elif 'ball' in name_lower:
            config['shape'] = 'circle_diagonal'
        elif 'butterfly' in name_lower:
            config['shape'] = 'diamond'
            config['marker'] = 'D'
        elif 'check' in name_lower or 'non-return' in name_lower:
            config['shape'] = 'triangle'
            config['marker'] = '^'
        else:
            config['shape'] = 'diamond_line'
            config['marker'] = 'D'
            
    elif category_lower == 'equipment':
        config['color'] = VLM_CATEGORY_COLORS['equipment']
        if any(x in name_lower for x in ['vessel', 'column', 'drum', 'separator']):
            config['shape'] = 'rectangle'
            config['marker'] = 's'
        elif any(x in name_lower for x in ['tank', 'storage']):
            config['shape'] = 'cylinder'
        elif any(x in name_lower for x in ['exchanger', 'cooler', 'heater', 'condenser', 'reboiler']):
            config['shape'] = 'parallel_lines'
        elif 'pump' in name_lower:
            config['shape'] = 'circle_triangle'
        else:
            config['shape'] = 'rectangle'
            config['marker'] = 's'
            
    elif category_lower == 'instrument':
        config['color'] = VLM_CATEGORY_COLORS['instrument']
        config['shape'] = 'circle'
        config['marker'] = 'o'
        config['size_base'] = 80
        
    elif category_lower == 'opc':
        config['color'] = VLM_CATEGORY_COLORS['OPC']
        config['shape'] = 'arrow'
        if direction == 'Left':
            config['marker'] = '<'
        elif direction == 'Right':
            config['marker'] = '>'
        elif direction == 'Top':
            config['marker'] = '^'
        elif direction == 'Bottom':
            config['marker'] = 'v'
        else:
            config['marker'] = '>'
            
    elif category_lower == 'nozzle':
        config['color'] = VLM_CATEGORY_COLORS['nozzle']
        config['shape'] = 'perpendicular'
        config['marker'] = '|'
        config['size_base'] = 60
        
    elif category_lower == 'fitting':
        config['color'] = VLM_CATEGORY_COLORS['fitting']
        if 'tee' in name_lower:
            config['shape'] = 'tee'
        elif 'elbow' in name_lower or 'bend' in name_lower:
            config['shape'] = 'elbow'
        elif 'reducer' in name_lower:
            config['shape'] = 'trapezoid'
        elif 'flange' in name_lower:
            config['shape'] = 'double_line'
        elif 'cap' in name_lower or 'plug' in name_lower:
            config['shape'] = 'square'
            config['marker'] = 's'
        else:
            config['shape'] = 'circle'
            config['marker'] = 'o'
    
    return config


def draw_icon(ax, x: float, y: float, config: Dict[str, Any], 
              size_scale: float = 1.0, name: str = '', confidence: float = 0.5):
    """
    Draw a P&ID icon at the specified position.
    
    Args:
        ax: Matplotlib axes
        x, y: Center position
        config: Icon configuration from get_icon_for_symbol()
        size_scale: Scaling factor based on confidence (0.5 to 1.5)
        name: Symbol name for annotation
        confidence: Detection confidence
    """
    shape = config['shape']
    color = config['color']
    rotation = config['rotation']
    base_size = config['size_base'] * size_scale
    
    # Calculate actual pixel size
    size = base_size / 1000  # Normalize to 0-1000 coordinate space
    
    if shape == 'circle' or shape == 'circle_cross':
        # Draw circle
        circle = patches.Circle((x, y), size/2, facecolor='none', 
                                 edgecolor=color, linewidth=2)
        ax.add_patch(circle)
        if shape == 'circle_cross':
            # Add cross inside
            ax.plot([x - size/3, x + size/3], [y, y], color=color, linewidth=1.5)
            ax.plot([x, x], [y - size/3, y + size/3], color=color, linewidth=1.5)
    
    elif shape == 'circle_diagonal':
        # Circle with diagonal line (ball valve)
        circle = patches.Circle((x, y), size/2, facecolor='none', 
                                 edgecolor=color, linewidth=2)
        ax.add_patch(circle)
        # Diagonal line
        offset = size/3
        ax.plot([x - offset, x + offset], [y + offset, y - offset], 
                color=color, linewidth=1.5)
    
    elif shape == 'circle_triangle':
        # Circle with triangle inside (pump)
        circle = patches.Circle((x, y), size/2, facecolor='none', 
                                 edgecolor=color, linewidth=2)
        ax.add_patch(circle)
        # Triangle pointing right
        tri_size = size/4
        triangle = patches.RegularPolygon((x + tri_size/2, y), 3, radius=tri_size,
                                           orientation=0, facecolor=color, edgecolor=color)
        ax.add_patch(triangle)
    
    elif shape == 'diamond':
        # Diamond shape (butterfly valve)
        diamond = patches.RegularPolygon((x, y), 4, radius=size/2,
                                          orientation=np.pi/4, facecolor='none',
                                          edgecolor=color, linewidth=2)
        ax.add_patch(diamond)
    
    elif shape == 'diamond_line':
        # Diamond with line through (generic valve)
        diamond = patches.RegularPolygon((x, y), 4, radius=size/2,
                                          orientation=np.pi/4, facecolor='none',
                                          edgecolor=color, linewidth=2)
        ax.add_patch(diamond)
        # Horizontal line through center
        ax.plot([x - size/2, x + size/2], [y, y], color=color, linewidth=1.5)
    
    elif shape == 'triangle':
        # Triangle (check valve) - oriented based on direction
        if rotation == 180:
            orientation = np.pi  # Pointing left
        elif rotation == 90:
            orientation = np.pi/2  # Pointing up
        elif rotation == -90:
            orientation = -np.pi/2  # Pointing down
        else:
            orientation = 0  # Pointing right
        triangle = patches.RegularPolygon((x, y), 3, radius=size/2,
                                           orientation=orientation, facecolor=color,
                                           edgecolor=color, alpha=0.8)
        ax.add_patch(triangle)
    
    elif shape == 'double_triangle':
        # Two triangles pointing at each other (gate valve)
        tri_size = size/3
        # Left triangle pointing right
        tri1 = patches.RegularPolygon((x - tri_size/2, y), 3, radius=tri_size,
                                       orientation=0, facecolor=color, edgecolor=color)
        ax.add_patch(tri1)
        # Right triangle pointing left
        tri2 = patches.RegularPolygon((x + tri_size/2, y), 3, radius=tri_size,
                                       orientation=np.pi, facecolor=color, edgecolor=color)
        ax.add_patch(tri2)
    
    elif shape == 'rectangle':
        # Rectangle (vessel, equipment)
        rect = patches.Rectangle((x - size/2, y - size/3), size, size/1.5,
                                  facecolor='none', edgecolor=color, linewidth=2)
        ax.add_patch(rect)
    
    elif shape == 'cylinder':
        # Cylinder shape (tank) - rectangle with curved top/bottom
        from matplotlib.patches import Arc
        # Main rectangle body
        rect_height = size/1.5
        rect = patches.Rectangle((x - size/2, y - rect_height/2), size, rect_height,
                                  facecolor='none', edgecolor=color, linewidth=2)
        ax.add_patch(rect)
        # Top arc
        arc_top = Arc((x, y + rect_height/2), size, size/3, angle=0, theta1=0, theta2=180,
                       edgecolor=color, linewidth=2)
        ax.add_patch(arc_top)
        # Bottom arc
        arc_bottom = Arc((x, y - rect_height/2), size, size/3, angle=0, theta1=180, theta2=360,
                          edgecolor=color, linewidth=2)
        ax.add_patch(arc_bottom)
    
    elif shape == 'parallel_lines':
        # Two parallel lines with connections (heat exchanger)
        line_sep = size/6
        ax.plot([x - size/2, x + size/2], [y - line_sep, y - line_sep], 
                color=color, linewidth=2)
        ax.plot([x - size/2, x + size/2], [y + line_sep, y + line_sep], 
                color=color, linewidth=2)
        # Connection lines at ends
        ax.plot([x - size/2, x - size/2], [y - line_sep, y + line_sep], 
                color=color, linewidth=1.5)
        ax.plot([x + size/2, x + size/2], [y - line_sep, y + line_sep], 
                color=color, linewidth=1.5)
    
    elif shape == 'arrow':
        # Arrow for OPC
        arrow_scale = size * 0.5
        if rotation == 180:  # Left
            dx, dy = -arrow_scale, 0
        elif rotation == 90:  # Up
            dx, dy = 0, arrow_scale
        elif rotation == -90:  # Down
            dx, dy = 0, -arrow_scale
        else:  # Right
            dx, dy = arrow_scale, 0
        ax.annotate('', xy=(x + dx, y + dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle='->', color=color, lw=2))
    
    elif shape == 'perpendicular':
        # Perpendicular line (nozzle)
        line_len = size/2
        if rotation == 90 or rotation == -90:
            ax.plot([x, x], [y - line_len, y + line_len], color=color, linewidth=2)
        else:
            ax.plot([x - line_len, x + line_len], [y, y], color=color, linewidth=2)
    
    elif shape == 'tee':
        # T-shape fitting
        arm_len = size/2
        # Vertical line
        ax.plot([x, x], [y - arm_len, y + arm_len], color=color, linewidth=2)
        # Horizontal line (one side for tee)
        ax.plot([x, x + arm_len], [y, y], color=color, linewidth=2)
    
    elif shape == 'elbow':
        # L-shape fitting
        arm_len = size/2
        ax.plot([x, x], [y, y + arm_len], color=color, linewidth=2)
        ax.plot([x, x + arm_len], [y, y], color=color, linewidth=2)
    
    elif shape == 'trapezoid':
        # Trapezoid (reducer)
        from matplotlib.patches import Polygon
        trap_width = size/2
        trap_height = size/2
        points = [(x - trap_width, y - trap_height/2),
                  (x + trap_width, y - trap_height/3),
                  (x + trap_width, y + trap_height/3),
                  (x - trap_width, y + trap_height/2)]
        trapezoid = Polygon(points, facecolor='none', edgecolor=color, linewidth=2)
        ax.add_patch(trapezoid)
    
    elif shape == 'double_line':
        # Two parallel short lines (flange)
        line_len = size/2
        line_sep = size/6
        ax.plot([x - line_len, x + line_len], [y - line_sep, y - line_sep], 
                color=color, linewidth=2)
        ax.plot([x - line_len, x + line_len], [y + line_sep, y + line_sep], 
                color=color, linewidth=2)
    
    elif shape == 'square':
        # Square (cap)
        sq_size = size/2
        square = patches.Rectangle((x - sq_size/2, y - sq_size/2), sq_size, sq_size,
                                    facecolor=color, edgecolor=color, alpha=0.8)
        ax.add_patch(square)
    
    else:
        # Fallback: simple circle
        circle = patches.Circle((x, y), size/3, facecolor='none', 
                                 edgecolor=color, linewidth=2)
        ax.add_patch(circle)
    
    # Add confidence score as small text below the icon
    ax.text(x, y - size/1.5, f'{confidence:.2f}', fontsize=6, 
            ha='center', va='top', color=color, fontweight='normal',
            alpha=0.9)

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


def render_vlm_findings(
    vlm_data: Dict[str, Any],
    output_path: str,
    bg_image_path: Optional[str] = None,
    image_size: Tuple[int, int] = (1200, 800),
    dpi: int = 150
) -> None:
    """
    Render VLM detection findings from Step 3 (Hybrid Detection Strategy).
    
    Creates a composite visualization showing:
    1. VLM Detection Overlay View - bounding boxes with confidence-based styling
    2. Confidence Heatmap Panel - distribution by category
    3. Detection Summary Panel - statistics and unique symbols
    
    Args:
        vlm_data: Dict with 'symbol_detections', 'pipe_detections', 'equipment_detections'
                  from AI module (Step 3 output)
        output_path: Path to save the visualization image
        bg_image_path: Optional path to background image (original drawing render)
        image_size: Tuple of (width, height) for the output image
        dpi: Resolution for saving the image (default 150)
    
    Example:
        vlm_data = {
            'symbol_detections': [...],  # From detect_symbols()
            'pipe_detections': {...},     # From detect_pipes_and_text()
            'equipment_detections': [...] # Equipment from pipe detection
        }
        render_vlm_findings(vlm_data, 'vlm_debug.png', bg_image_path='main.png')
    """
    # Extract detection lists from vlm_data
    symbol_detections = vlm_data.get('symbol_detections', [])
    pipe_detections = vlm_data.get('pipe_detections', {})
    equipment_detections = vlm_data.get('equipment_detections', [])
    
    # Also check if pipe_detections is a dict with nested lists
    if isinstance(pipe_detections, dict):
        pipes = pipe_detections.get('pipes', [])
        pipe_tags = pipe_detections.get('pipe_tags', [])
        opcs = pipe_detections.get('opcs', [])
        vlm_equipment = pipe_detections.get('equipment', [])
    else:
        pipes = []
        pipe_tags = []
        opcs = []
        vlm_equipment = []
    
    # Combine equipment from both sources
    all_equipment = list(equipment_detections) + list(vlm_equipment)
    
    # Create figure with custom layout
    # Layout: [Overlay View | Heatmap Panel]
    #         [Summary Panel (full width)]
    fig = plt.figure(figsize=(16, 12), dpi=dpi)
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], width_ratios=[3, 1])
    
    ax_overlay = fig.add_subplot(gs[0, 0])
    ax_heatmap = fig.add_subplot(gs[0, 1])
    ax_summary = fig.add_subplot(gs[1, :])
    
    # ==========================================
    # 1. VLM Detection Overlay View
    # ==========================================
    ax_overlay.set_xlim(0, 1000)
    ax_overlay.set_ylim(1000, 0)  # Inverted Y for image coordinates
    ax_overlay.set_aspect('equal')
    ax_overlay.set_title('VLM Detection Overlay View', fontsize=14, fontweight='bold')
    ax_overlay.set_xlabel('X (normalized 0-1000)')
    ax_overlay.set_ylabel('Y (normalized 0-1000)')
    
    # Draw background image if provided
    if bg_image_path and os.path.exists(bg_image_path):
        try:
            img = plt.imread(bg_image_path)
            ax_overlay.imshow(img, extent=[0, 1000, 1000, 0], origin='upper', alpha=0.4)
        except Exception as e:
            print(f"  Warning: Could not load background image: {e}")
            ax_overlay.set_facecolor('#f0f0f0')
    else:
        ax_overlay.set_facecolor('#f0f0f0')
    
    # Helper function to convert bbox from normalized [ymin, xmin, ymax, xmax] to rectangle
    def bbox_to_rect(bbox: List[float]) -> Tuple[float, float, float, float]:
        """Convert [ymin, xmin, ymax, xmax] to (x, y, width, height)."""
        ymin, xmin, ymax, xmax = bbox
        return xmin, ymin, xmax - xmin, ymax - ymin
    
    # Track drawn categories for legend
    drawn_categories = set()
    
    # Draw symbol detections with icons
    for detection in symbol_detections:
        name = detection.get('name', 'Unknown')
        category = detection.get('category', 'other')
        bbox = detection.get('bbox', [])
        confidence = detection.get('confidence', 0.5)
        direction = detection.get('direction', None)
        
        if not bbox or len(bbox) != 4:
            continue
        
        color = VLM_CATEGORY_COLORS.get(category, VLM_CATEGORY_COLORS['other'])
        
        # Box thickness proportional to confidence (1-4 pixels)
        linewidth = 1 + int(confidence * 3)
        
        # Convert bbox to rectangle
        x, y, width, height = bbox_to_rect(bbox)
        
        # Calculate center of bbox for icon placement
        center_x = x + width / 2
        center_y = y + height / 2
        
        # Draw bounding box (lighter, background only)
        rect = patches.Rectangle(
            (x, y), width, height,
            linewidth=linewidth,
            edgecolor=color,
            facecolor=color,
            alpha=0.1
        )
        ax_overlay.add_patch(rect)
        
        # Draw edge line separately for better visibility
        edge_rect = patches.Rectangle(
            (x, y), width, height,
            linewidth=linewidth,
            edgecolor=color,
            facecolor='none',
            alpha=0.6
        )
        ax_overlay.add_patch(edge_rect)
        
        # Get icon configuration
        icon_config = get_icon_for_symbol(name, category, direction)
        
        # Calculate size scale based on confidence (0.7 to 1.3)
        size_scale = 0.7 + confidence * 0.6
        
        # Draw the icon at the center of the bounding box
        draw_icon(ax_overlay, center_x, center_y, icon_config, 
                  size_scale=size_scale, name=name, confidence=confidence)
        
        # Draw direction arrow if available (in addition to icon rotation)
        if direction and direction in DIRECTION_ARROWS and category.lower() not in ['valve', 'opc']:
            dx, dy = DIRECTION_ARROWS[direction]
            arrow_scale = min(width, height) * 0.25
            ax_overlay.annotate(
                '',
                xy=(center_x + dx * arrow_scale, center_y - dy * arrow_scale),
                xytext=(center_x, center_y),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.5, alpha=0.6)
            )
        
        drawn_categories.add(category)
    
    # Draw equipment detections (from pipe detection)
    for equip in all_equipment:
        tag = equip.get('tag', '')
        name = equip.get('name', 'Equipment')
        bbox = equip.get('bbox', [])
        confidence = equip.get('confidence', 0.8)
        
        if not bbox or len(bbox) != 4:
            continue
        
        color = VLM_CATEGORY_COLORS['equipment']
        x, y, width, height = bbox_to_rect(bbox)
        
        # Calculate center
        center_x = x + width / 2
        center_y = y + height / 2
        
        # Draw bounding box (solid line for equipment)
        rect = patches.Rectangle(
            (x, y), width, height,
            linewidth=2,
            edgecolor=color,
            facecolor=color,
            alpha=0.1
        )
        ax_overlay.add_patch(rect)
        
        edge_rect = patches.Rectangle(
            (x, y), width, height,
            linewidth=2,
            edgecolor=color,
            facecolor='none',
            linestyle='--',
            alpha=0.7
        )
        ax_overlay.add_patch(edge_rect)
        
        # Draw equipment icon
        icon_config = get_icon_for_symbol(name, 'equipment', None)
        size_scale = 0.8 + confidence * 0.4
        draw_icon(ax_overlay, center_x, center_y, icon_config,
                  size_scale=size_scale, name=name, confidence=confidence)
        
        # Add equipment tag below icon if available
        if tag:
            ax_overlay.text(
                center_x, y + height + 10, tag,
                fontsize=6, ha='center', va='bottom',
                color=color, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor=color)
            )
        
        drawn_categories.add('equipment')
    
    # Draw OPCs (Off-Page Connectors)
    for opc in opcs:
        label = opc.get('label', '')
        position = opc.get('position', [])
        direction = opc.get('direction', '')
        confidence = opc.get('confidence', 0.8)
        
        if len(position) >= 2:
            px, py = position[0], position[1]
            color = VLM_CATEGORY_COLORS['OPC']
            
            # Draw OPC as directional arrow icon
            icon_config = get_icon_for_symbol('OPC', 'OPC', direction)
            size_scale = 0.8 + confidence * 0.4
            draw_icon(ax_overlay, px, py, icon_config,
                      size_scale=size_scale, name='OPC', confidence=confidence)
            
            # Add label
            if label:
                ax_overlay.text(
                    px, py - 20, label,
                    fontsize=6, ha='center', va='top',
                    color=color, fontweight='bold'
                )
            
            drawn_categories.add('OPC')
    
    # Draw pipe paths
    for pipe in pipes:
        path = pipe.get('approximate_path', [])
        if len(path) >= 2:
            xs = [p[0] for p in path]
            ys = [p[1] for p in path]
            ax_overlay.plot(xs, ys, 'b-', linewidth=1.5, alpha=0.5, label='Pipe Path' if 'Pipe Path' not in [t.get_text() for t in ax_overlay.texts] else '')
    
    # Add category color legend
    legend_elements = []
    for cat in sorted(drawn_categories):
        color = VLM_CATEGORY_COLORS.get(cat, VLM_CATEGORY_COLORS['other'])
        legend_elements.append(
            patches.Patch(facecolor=color, edgecolor=color, alpha=0.5, label=cat.capitalize())
        )
    
    if legend_elements:
        ax_overlay.legend(handles=legend_elements, loc='upper left', fontsize=8, 
                          title='Categories', title_fontsize=9)
    
    ax_overlay.grid(True, linestyle='--', alpha=0.3)
    
    # ==========================================
    # 2. Confidence Heatmap Panel
    # ==========================================
    ax_heatmap.set_title('Confidence by Category', fontsize=12, fontweight='bold')
    
    # Collect confidence statistics
    category_stats: Dict[str, Dict[str, Any]] = {}
    for detection in symbol_detections:
        category = detection.get('category', 'other')
        confidence = detection.get('confidence', 0)
        
        if category not in category_stats:
            category_stats[category] = {'confidences': [], 'count': 0}
        category_stats[category]['confidences'].append(confidence)
        category_stats[category]['count'] += 1
    
    # Prepare data for bar chart
    if category_stats:
        categories = list(category_stats.keys())
        avg_confidences = [np.mean(category_stats[cat]['confidences']) for cat in categories]
        counts = [category_stats[cat]['count'] for cat in categories]
        colors = [VLM_CATEGORY_COLORS.get(cat, VLM_CATEGORY_COLORS['other']) for cat in categories]
        
        # Create bar chart
        bars = ax_heatmap.barh(categories, avg_confidences, color=colors, alpha=0.7, edgecolor='black')
        
        # Add count labels
        for i, (bar, count) in enumerate(zip(bars, counts)):
            width = bar.get_width()
            ax_heatmap.text(
                width + 0.02, bar.get_y() + bar.get_height()/2,
                f'{count} items',
                ha='left', va='center', fontsize=9, fontweight='bold'
            )
        
        ax_heatmap.set_xlabel('Average Confidence', fontsize=10)
        ax_heatmap.set_xlim(0, 1.1)
        ax_heatmap.grid(True, axis='x', linestyle='--', alpha=0.5)
    else:
        ax_heatmap.text(0.5, 0.5, 'No detections', ha='center', va='center', transform=ax_heatmap.transAxes)
    
    # ==========================================
    # 3. Detection Summary Panel
    # ==========================================
    ax_summary.set_xlim(0, 1)
    ax_summary.set_ylim(0, 1)
    ax_summary.axis('off')
    ax_summary.set_title('Detection Summary', fontsize=12, fontweight='bold', pad=10)
    
    # Calculate statistics
    total_detections = len(symbol_detections)
    high_conf = sum(1 for d in symbol_detections if d.get('confidence', 0) > 0.9)
    medium_conf = sum(1 for d in symbol_detections if 0.7 <= d.get('confidence', 0) <= 0.9)
    low_conf = sum(1 for d in symbol_detections if d.get('confidence', 0) < 0.7)
    
    # Get unique symbol names
    unique_names = sorted(set(d.get('name', 'Unknown') for d in symbol_detections))
    
    # Build summary text
    summary_lines = [
        f"Total Detections: {total_detections}",
        f"  • High Confidence (>0.9): {high_conf}",
        f"  • Medium Confidence (0.7-0.9): {medium_conf}",
        f"  • Low Confidence (<0.7): {low_conf}",
        "",
        f"Unique Symbols Detected ({len(unique_names)} types):"
    ]
    
    # Add unique names (grouped by category)
    symbols_by_category: Dict[str, List[str]] = {}
    for detection in symbol_detections:
        cat = detection.get('category', 'other')
        name = detection.get('name', 'Unknown')
        if cat not in symbols_by_category:
            symbols_by_category[cat] = set()
        symbols_by_category[cat].add(name)
    
    for cat in sorted(symbols_by_category.keys()):
        names = sorted(symbols_by_category[cat])
        summary_lines.append(f"  • {cat.capitalize()}: {', '.join(names)}")
    
    # Add pipe/equipment stats
    summary_lines.append("")
    summary_lines.append(f"Additional Detections:")
    summary_lines.append(f"  • Pipes: {len(pipes)}")
    summary_lines.append(f"  • Pipe Tags: {len(pipe_tags)}")
    summary_lines.append(f"  • OPCs: {len(opcs)}")
    summary_lines.append(f"  • Equipment: {len(all_equipment)}")
    
    summary_text = '\n'.join(summary_lines)
    
    ax_summary.text(
        0.02, 0.98, summary_text,
        transform=ax_summary.transAxes,
        fontsize=9,
        verticalalignment='top',
        fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray')
    )
    
    # Add icon mapping legend on the right side of summary panel
    icon_legend_text = """Icon Legend:
┌─────────────────────────────────────┐
│ Valves (Red):                       │
│  ○+ = Globe Valve    ◆ = Butterfly │
│  ▷◁ = Gate Valve     ▶ = Check     │
│  ○/ = Ball Valve     ◈ = Generic   │
│                                     │
│ Equipment (Green):                  │
│  ▭ = Vessel/Column   ⚌ = Exchanger │
│  ⬭ = Tank            ⊙▶ = Pump     │
│                                     │
│ Instrument (Orange): ⊙ = Circle     │
│ OPC (Cyan):          ▶ = Arrow      │
│ Nozzle (Purple):     ⊥ = Perpendic  │
│ Fitting (Yellow):    ⊣ = Tee       │
│  └ = Elbow           ◺ = Reducer   │
└─────────────────────────────────────┘"""
    
    ax_summary.text(
        0.65, 0.98, icon_legend_text,
        transform=ax_summary.transAxes,
        fontsize=8,
        verticalalignment='top',
        fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#f8f8f8', alpha=0.9, edgecolor='gray')
    )
    
    # Save the figure
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"  VLM findings visualization saved to {output_path}")

