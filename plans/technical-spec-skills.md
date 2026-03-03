# Technical Specification: Skill-Based VLM Detection

## 1. Skill System Architecture

### 1.1 Base Skill Class

```python
# pipeline/skills/base.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
from PIL import Image
import json

@dataclass
class Detection:
    """Standardized detection result."""
    name: str
    category: str
    bbox: Tuple[int, int, int, int]  # [ymin, xmin, ymax, xmax] in 0-1000
    confidence: float
    direction: Optional[str] = None
    metadata: Dict[str, Any] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "bbox": self.bbox,
            "confidence": self.confidence,
            "direction": self.direction,
            "metadata": self.metadata or {}
        }

@dataclass
class SkillContext:
    """Context passed to skills during detection."""
    legend_examples: List[Dict[str, Any]]  # Symbol crops from legend
    region_description: str  # Description of current ROI
    neighbor_detections: List[Detection]  # Nearby detections for context
    scale: float  # Current detection scale (1.0 = full image)
    parent_detection: Optional[Detection] = None  # Parent for hierarchical

class DetectionSkill(ABC):
    """Base class for all detection skills."""
    
    def __init__(self, vlm_client, name: str):
        self.vlm = vlm_client
        self.name = name
        self.prompt_template = self._get_prompt_template()
        
    @abstractmethod
    def _get_prompt_template(self) -> str:
        """Return the prompt template for this skill."""
        pass
    
    @abstractmethod
    def get_target_categories(self) -> List[str]:
        """Return list of categories this skill detects."""
        pass
    
    def detect(
        self, 
        image_path: str, 
        region: Optional[Tuple[int, int, int, int]] = None,
        context: Optional[SkillContext] = None
    ) -> List[Detection]:
        """
        Execute detection using this skill.
        
        Args:
            image_path: Path to image (or cropped region)
            region: Optional [ymin, xmin, ymax, xmax] sub-region
            context: Skill context with legend examples, etc.
            
        Returns:
            List of Detection objects
        """
        # Build prompt with context
        prompt = self._build_prompt(context)
        
        # Call VLM
        response = self.vlm.detect_with_prompt(image_path, prompt, region)
        
        # Parse and validate
        detections = self._parse_response(response)
        
        # Post-process
        detections = self._post_process(detections, context)
        
        return detections
    
    def _build_prompt(self, context: Optional[SkillContext]) -> str:
        """Build the full prompt with context."""
        legend_str = self._format_legend_examples(context.legend_examples if context else [])
        
        return self.prompt_template.format(
            legend_examples=legend_str,
            target_categories=", ".join(self.get_target_categories()),
            region_description=context.region_description if context else "full drawing",
            neighbor_context=self._format_neighbors(context.neighbor_detections if context else [])
        )
    
    def _format_legend_examples(self, examples: List[Dict[str, Any]]) -> str:
        """Format legend examples for prompt."""
        if not examples:
            return "No specific examples available."
        
        lines = []
        for ex in examples[:5]:  # Limit to 5 examples to manage token count
            lines.append(f"- {ex['name']}: {ex.get('geometric_description', 'N/A')}")
        return "\n".join(lines)
    
    def _format_neighbors(self, neighbors: List[Detection]) -> str:
        """Format neighbor detections for context."""
        if not neighbors:
            return "None"
        
        categories = {}
        for n in neighbors:
            categories[n.category] = categories.get(n.category, 0) + 1
        
        return ", ".join([f"{k}: {v}" for k, v in categories.items()])
    
    def _parse_response(self, response: str) -> List[Detection]:
        """Parse VLM JSON response into Detection objects."""
        try:
            data = json.loads(response)
            if isinstance(data, dict):
                data = data.get("detections", data.get("symbols", []))
            
            detections = []
            for item in data:
                det = Detection(
                    name=item.get("name", "Unknown"),
                    category=item.get("category", "other"),
                    bbox=item.get("bbox", [0, 0, 10, 10]),
                    confidence=item.get("confidence", 0.5),
                    direction=item.get("direction"),
                    metadata=item.get("metadata", {})
                )
                detections.append(det)
            
            return detections
        except json.JSONDecodeError as e:
            print(f"Failed to parse skill response: {e}")
            return []
    
    def _post_process(
        self, 
        detections: List[Detection], 
        context: Optional[SkillContext]
    ) -> List[Detection]:
        """Post-process detections (can be overridden)."""
        # Default: filter by minimum confidence
        min_conf = 0.3
        return [d for d in detections if d.confidence >= min_conf]
```

### 1.2 Valve Detection Skill

```python
# pipeline/skills/valve_skill.py

from .base import DetectionSkill, Detection, SkillContext
from typing import List, Dict, Any

class ValveDetectionSkill(DetectionSkill):
    """Skill for detecting valves in P&ID drawings."""
    
    VALVE_TYPES = [
        "Globe Valve", "Gate Valve", "Ball Valve", "Butterfly Valve",
        "Check Valve", "Plug Valve", "Needle Valve", "Diaphragm Valve",
        "Safety Valve", "Relief Valve", "Control Valve"
    ]
    
    def _get_prompt_template(self) -> str:
        return """/no_think

## Task: Valve Detection
Detect ALL valves in this P&ID drawing region.

## Known Valve Types from Legend:
{legend_examples}

## Complete Valve Type List:
- Globe Valve: Two triangles with circle overlay
- Gate Valve: Two triangles pointing at each other
- Ball Valve: Circle with diagonal/horizontal line
- Butterfly Valve: Diamond or double-arrow shape
- Check Valve: Triangle pointing in flow direction
- Plug Valve: Rectangle with center line

## Detection Guidelines:
1. Valves appear along pipe lines (blue/cyan lines)
2. Look for characteristic shapes at pipe junctions
3. Valves are typically small (20-60 pixels in original image)
4. Pay attention to orientation - indicates flow direction

## Output Format:
Return JSON array with:
{{
  "name": "exact valve type from list",
  "category": "valve",
  "bbox": [ymin, xmin, ymax, xmax] normalized 0-1000,
  "confidence": 0.0-1.0,
  "direction": "Left|Right|Top|Bottom|Horizontal|Vertical"
}}

## Context:
Region: {region_description}
Nearby components: {neighbor_context}

IMPORTANT: Be thorough - valves can be small and clustered together. Check along ALL visible pipes.
"""
    
    def get_target_categories(self) -> List[str]:
        return ["valve"]
    
    def _post_process(
        self, 
        detections: List[Detection], 
        context: SkillContext
    ) -> List[Detection]:
        """Valve-specific post-processing."""
        # Parent class filtering
        detections = super()._post_process(detections, context)
        
        # Normalize valve names
        for det in detections:
            det.name = self._normalize_valve_name(det.name)
        
        # Remove duplicates (valves very close to each other)
        detections = self._remove_duplicates(detections, iou_threshold=0.3)
        
        return detections
    
    def _normalize_valve_name(self, name: str) -> str:
        """Normalize valve name to standard form."""
        name_lower = name.lower()
        
        mappings = {
            "globe": "Globe Valve",
            "gate": "Gate Valve",
            "ball": "Ball Valve",
            "butterfly": "Butterfly Valve",
            "check": "Check Valve",
            "plug": "Plug Valve",
            "needle": "Needle Valve",
            "diaphragm": "Diaphragm Valve",
            "safety": "Safety Valve",
            "relief": "Relief Valve",
            "control": "Control Valve"
        }
        
        for key, standard in mappings.items():
            if key in name_lower:
                return standard
        
        return name if name in self.VALVE_TYPES else "Gate Valve"
    
    def _remove_duplicates(
        self, 
        detections: List[Detection], 
        iou_threshold: float
    ) -> List[Detection]:
        """Remove duplicate valve detections."""
        if not detections:
            return []
        
        # Sort by confidence
        sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
        
        kept = []
        for det in sorted_dets:
            # Check if overlaps with already kept detection
            is_duplicate = False
            for kept_det in kept:
                if self._calculate_iou(det.bbox, kept_det.bbox) > iou_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                kept.append(det)
        
        return kept
    
    def _calculate_iou(
        self, 
        bbox1: tuple, 
        bbox2: tuple
    ) -> float:
        """Calculate Intersection over Union for two bboxes."""
        y1_min, x1_min, y1_max, x1_max = bbox1
        y2_min, x2_min, y2_max, x2_max = bbox2
        
        # Intersection
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        if xi_max <= xi_min or yi_max <= yi_min:
            return 0.0
        
        intersection = (xi_max - xi_min) * (yi_max - yi_min)
        
        # Union
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
```

### 1.3 Instrument Detection Skill

```python
# pipeline/skills/instrument_skill.py

from .base import DetectionSkill, Detection, SkillContext
from typing import List

class InstrumentDetectionSkill(DetectionSkill):
    """Skill for detecting instruments in P&ID drawings."""
    
    def _get_prompt_template(self) -> str:
        return """/no_think

## Task: Instrument Detection
Detect ALL instruments and instrument connections in this region.

## Known Instruments from Legend:
{legend_examples}

## Common Instrument Types:
- Pressure Indicator (PI): Circle with line to pipe
- Temperature Indicator (TI): Circle with line to pipe
- Flow Indicator (FI): Circle with line to pipe
- Level Indicator (LI): Circle with line to vessel
- Control Loop: Circle with connection line and tag

## Detection Guidelines:
1. Instruments appear as circles (typically 15-40 pixels diameter)
2. Connected to pipes or equipment by thin lines
3. Often have tag labels nearby (e.g., "PI-101", "TE-201")
4. May appear in clusters near equipment
5. Distinguish from nozzles (nozzles are typically square/rectangular connections)

## Output Format:
Return JSON array with:
{{
  "name": "instrument type",
  "category": "instrument",
  "bbox": [ymin, xmin, ymax, xmax] normalized 0-1000,
  "confidence": 0.0-1.0,
  "direction": orientation of connection line
}}

## Context:
Region: {region_description}
Nearby equipment: {neighbor_context}

IMPORTANT: Instruments are easily missed - they are small circles. Look carefully near equipment and along pipes.
"""
    
    def get_target_categories(self) -> List[str]:
        return ["instrument"]
    
    def _post_process(self, detections: List[Detection], context: SkillContext) -> List[Detection]:
        """Instrument-specific post-processing."""
        detections = super()._post_process(detections, context)
        
        # Instruments should be relatively small
        valid_instruments = []
        for det in detections:
            ymin, xmin, ymax, xmax = det.bbox
            height = ymax - ymin
            width = xmax - xmin
            
            # Instruments typically have aspect ratio close to 1 (circles)
            # and are relatively small
            aspect_ratio = max(width, height) / max(min(width, height), 1)
            
            if aspect_ratio < 2.0:  # Not too elongated
                valid_instruments.append(det)
        
        return valid_instruments
```

### 1.4 Equipment Detection Skill

```python
# pipeline/skills/equipment_skill.py

from .base import DetectionSkill, Detection, SkillContext
from typing import List, Dict, Any

class EquipmentDetectionSkill(DetectionSkill):
    """Skill for detecting equipment in P&ID drawings."""
    
    EQUIPMENT_PATTERNS = {
        "E": "Heat Exchanger",
        "C": "Column",
        "P": "Pump",
        "T": "Tank",
        "V": "Vessel",
        "R": "Reactor"
    }
    
    def _get_prompt_template(self) -> str:
        return """/no_think

## Task: Equipment Detection
Detect ALL equipment items in this region.

## Known Equipment from Legend:
{legend_examples}

## Equipment Types to Detect:
- Heat Exchanger: Rectangular box with internal zigzag pattern or two circles
- Column: Tall vertical rectangle/cylinder
- Vessel: Horizontal or vertical cylinder/circle
- Pump: Circle with triangle attachment
- Tank: Large rectangle or circle with rounded ends
- Reactor: Vertical vessel with internal details

## Detection Guidelines:
1. Equipment is LARGE compared to valves and instruments
2. Has equipment tags nearby (e.g., "E033006", "C033001", "P033001")
3. Contains multiple nozzle connections (labeled -A, -B, -C, -D)
4. Central to pipe routing - pipes connect TO equipment
5. May have instrumentation nearby

## Output Format:
Return JSON array with:
{{
  "name": "equipment type",
  "category": "equipment",
  "bbox": [ymin, xmin, ymax, xmax] normalized 0-1000,
  "confidence": 0.0-1.0,
  "metadata": {{
    "tag": "equipment tag if visible",
    "has_nozzles": true/false
  }}
}}

## Context:
Region: {region_description}
Nearby pipes: {neighbor_context}

IMPORTANT: Look for the equipment tag (format: Letter + 6 digits like E033006). This confirms equipment identification.
"""
    
    def get_target_categories(self) -> List[str]:
        return ["equipment"]
    
    def _post_process(self, detections: List[Detection], context: SkillContext) -> List[Detection]:
        """Equipment-specific post-processing."""
        detections = super()._post_process(detections, context)
        
        # Merge overlapping equipment detections
        detections = self._merge_overlapping(detections, iou_threshold=0.5)
        
        return detections
    
    def _merge_overlapping(self, detections: List[Detection], iou_threshold: float) -> List[Detection]:
        """Merge overlapping equipment detections (same physical equipment)."""
        if not detections:
            return []
        
        # Group by overlap
        groups = []
        used = set()
        
        for i, det1 in enumerate(detections):
            if i in used:
                continue
            
            group = [det1]
            used.add(i)
            
            for j, det2 in enumerate(detections[i+1:], start=i+1):
                if j in used:
                    continue
                
                if self._calculate_iou(det1.bbox, det2.bbox) > iou_threshold:
                    group.append(det2)
                    used.add(j)
            
            groups.append(group)
        
        # Merge each group into single detection
        merged = []
        for group in groups:
            if len(group) == 1:
                merged.append(group[0])
            else:
                # Use highest confidence detection
                best = max(group, key=lambda d: d.confidence)
                
                # Expand bbox to cover all
                all_bboxes = [d.bbox for d in group]
                ymin = min(b[0] for b in all_bboxes)
                xmin = min(b[1] for b in all_bboxes)
                ymax = max(b[2] for b in all_bboxes)
                xmax = max(b[3] for b in all_bboxes)
                
                merged_det = Detection(
                    name=best.name,
                    category=best.category,
                    bbox=(ymin, xmin, ymax, xmax),
                    confidence=best.confidence,
                    direction=best.direction,
                    metadata={**best.metadata, "merged_count": len(group)}
                )
                merged.append(merged_det)
        
        return merged
```

## 2. Multi-Scale Detection Framework

```python
# pipeline/multiscale.py

from typing import List, Tuple, Dict, Any
from PIL import Image
import os

class ScalePyramid:
    """Generates and manages image scales for multi-scale detection."""
    
    def __init__(self, image_path: str, scales: List[float] = None):
        self.image_path = image_path
        self.image = Image.open(image_path)
        self.width, self.height = self.image.size
        self.scales = scales or [1.0, 0.5, 0.25]  # Full, half, quarter
        
    def generate_scales(self) -> Dict[float, str]:
        """Generate scaled versions of the image."""
        scale_paths = {}
        base_name = os.path.splitext(self.image_path)[0]
        
        for scale in self.scales:
            new_width = int(self.width * scale)
            new_height = int(self.height * scale)
            
            scaled_img = self.image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            scale_path = f"{base_name}_scale_{scale}.png"
            scaled_img.save(scale_path)
            scale_paths[scale] = scale_path
        
        return scale_paths
    
    def map_detection_to_original(
        self, 
        detection_bbox: Tuple[int, int, int, int],
        scale: float
    ) -> Tuple[int, int, int, int]:
        """Map detection coordinates from scaled image back to original."""
        ymin, xmin, ymax, xmax = detection_bbox
        
        # Scale back to original coordinates
        return (
            int(ymin / scale),
            int(xmin / scale),
            int(ymax / scale),
            int(xmax / scale)
        )


class SlidingWindowDetector:
    """Sliding window detection with overlap handling."""
    
    def __init__(
        self, 
        window_size: Tuple[int, int] = (512, 512),
        overlap: float = 0.2,
        scale_pyramid: ScalePyramid = None
    ):
        self.window_width, self.window_height = window_size
        self.overlap = overlap
        self.scale_pyramid = scale_pyramid
    
    def generate_windows(
        self, 
        image_width: int, 
        image_height: int
    ) -> List[Tuple[int, int, int, int]]:
        """
        Generate sliding window coordinates.
        Returns list of (x1, y1, x2, y2) windows.
        """
        windows = []
        
        step_x = int(self.window_width * (1 - self.overlap))
        step_y = int(self.window_height * (1 - self.overlap))
        
        for y in range(0, image_height - self.window_height + 1, step_y):
            for x in range(0, image_width - self.window_width + 1, step_x):
                windows.append((x, y, x + self.window_width, y + self.window_height))
        
        # Add edge windows if needed
        if windows[-1][2] < image_width:
            for y in range(0, image_height - self.window_height + 1, step_y):
                x = image_width - self.window_width
                windows.append((x, y, image_width, y + self.window_height))
        
        if windows[-1][3] < image_height:
            for x in range(0, image_width - self.window_width + 1, step_x):
                y = image_height - self.window_height
                windows.append((x, y, x + self.window_width, image_height))
        
        return windows
    
    def detect_with_windows(
        self,
        image_path: str,
        skill,
        context_builder=None
    ) -> List[Any]:
        """
        Run detection on all windows and merge results.
        
        Args:
            image_path: Path to image
            skill: Detection skill to apply
            context_builder: Optional function to build context per window
        """
        from PIL import Image
        
        img = Image.open(image_path)
        width, height = img.size
        
        windows = self.generate_windows(width, height)
        all_detections = []
        
        for i, (x1, y1, x2, y2) in enumerate(windows):
            # Crop window
            window_img = img.crop((x1, y1, x2, y2))
            window_path = f"/tmp/window_{i}.png"
            window_img.save(window_path)
            
            # Build context for this window
            context = None
            if context_builder:
                context = context_builder(x1, y1, x2, y2)
            
            # Detect in window
            detections = skill.detect(window_path, region=None, context=context)
            
            # Map detections back to original image coordinates
            for det in detections:
                ymin, xmin, ymax, xmax = det.bbox
                # Map from window-local to image-global
                det.bbox = (
                    ymin + y1,
                    xmin + x1,
                    ymax + y1,
                    xmax + x1
                )
                all_detections.append(det)
        
        # Deduplicate across windows
        return self._deduplicate_window_detections(all_detections)
    
    def _deduplicate_window_detections(self, detections: List[Any]) -> List[Any]:
        """Remove duplicates from overlapping windows."""
        if not detections:
            return []
        
        # Sort by confidence
        sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
        
        kept = []
        for det in sorted_dets:
            is_duplicate = False
            for kept_det in kept:
                if self._bbox_overlap(det.bbox, kept_det.bbox, threshold=0.3):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                kept.append(det)
        
        return kept
    
    def _bbox_overlap(
        self, 
        bbox1: tuple, 
        bbox2: tuple, 
        threshold: float
    ) -> bool:
        """Check if two bboxes overlap significantly."""
        y1_min, x1_min, y1_max, x1_max = bbox1
        y2_min, x2_min, y2_max, x2_max = bbox2
        
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        if xi_max <= xi_min or yi_max <= yi_min:
            return False
        
        intersection = (xi_max - xi_min) * (yi_max - yi_min)
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        
        iou = intersection / (area1 + area2 - intersection)
        return iou > threshold
```

## 3. Iterative Refinement System

```python
# pipeline/iterative.py

from typing import List, Dict, Any, Tuple
import numpy as np

class DetectionRefiner:
    """Iterative detection refinement system."""
    
    def __init__(self, vlm_client):
        self.vlm = vlm_client
        
    def refine_detections(
        self,
        image_path: str,
        initial_detections: List[Any],
        skills: Dict[str, Any],
        max_iterations: int = 3
    ) -> List[Any]:
        """
        Iteratively refine detections to fill gaps.
        
        Args:
            image_path: Path to main drawing
            initial_detections: First-pass detections
            skills: Dictionary of skills by category
            max_iterations: Maximum refinement iterations
            
        Returns:
            Refined detection list
        """
        all_detections = list(initial_detections)
        
        for iteration in range(max_iterations):
            print(f"\n--- Refinement Iteration {iteration + 1} ---")
            
            # 1. Analyze coverage
            coverage_map = self._build_coverage_map(all_detections, image_path)
            gaps = self._identify_gaps(coverage_map)
            
            if not gaps:
                print("No significant gaps found. Stopping refinement.")
                break
            
            print(f"Found {len(gaps)} gaps to investigate")
            
            # 2. Targeted detection in gap regions
            new_detections = []
            for gap in gaps[:5]:  # Limit to top 5 gaps per iteration
                gap_detections = self._detect_in_gap(
                    image_path, gap, all_detections, skills
                )
                new_detections.extend(gap_detections)
            
            if not new_detections:
                print("No new detections in this iteration.")
                break
            
            print(f"Found {len(new_detections)} new detections")
            
            # 3. Merge and deduplicate
            all_detections = self._merge_detection_rounds(
                all_detections, new_detections
            )
            
            print(f"Total detections: {len(all_detections)}")
        
        return all_detections
    
    def _build_coverage_map(
        self, 
        detections: List[Any], 
        image_path: str
    ) -> np.ndarray:
        """
        Build a spatial coverage map showing detection density.
        Returns a grid where high values = detected, low values = gaps.
        """
        from PIL import Image
        
        img = Image.open(image_path)
        width, height = img.size
        
        # Create coarse grid (e.g., 20x20)
        grid_h, grid_w = 20, 20
        cell_h = height / grid_h
        cell_w = width / grid_w
        
        coverage = np.zeros((grid_h, grid_w))
        
        for det in detections:
            ymin, xmin, ymax, xmax = det.bbox
            
            # Convert to grid coordinates
            gy_min = int(ymin / cell_h)
            gx_min = int(xmin / cell_w)
            gy_max = int(ymax / cell_h) + 1
            gx_max = int(xmax / cell_w) + 1
            
            # Clip to grid bounds
            gy_min = max(0, min(gy_min, grid_h - 1))
            gx_min = max(0, min(gx_min, grid_w - 1))
            gy_max = max(0, min(gy_max, grid_h))
            gx_max = max(0, min(gx_max, grid_w))
            
            # Increment coverage in affected cells
            coverage[gy_min:gy_max, gx_min:gx_max] += 1
        
        return coverage
    
    def _identify_gaps(self, coverage_map: np.ndarray) -> List[Dict[str, Any]]:
        """
        Identify low-coverage regions (gaps) in the coverage map.
        """
        from scipy.ndimage import minimum_filter
        
        # Apply minimum filter to find local minima
        local_min = minimum_filter(coverage_map, size=3, mode='constant', cval=999)
        
        gaps = []
        grid_h, grid_w = coverage_map.shape
        
        for i in range(grid_h):
            for j in range(grid_w):
                # If this cell has very low coverage and is a local minimum
                if coverage_map[i, j] < 2 and coverage_map[i, j] == local_min[i, j]:
                    gaps.append({
                        "grid_y": i,
                        "grid_x": j,
                        "coverage": coverage_map[i, j],
                        "priority": 2 - coverage_map[i, j]  # Lower coverage = higher priority
                    })
        
        # Sort by priority (ascending coverage)
        gaps.sort(key=lambda g: g["coverage"])
        
        return gaps
    
    def _detect_in_gap(
        self,
        image_path: str,
        gap: Dict[str, Any],
        existing_detections: List[Any],
        skills: Dict[str, Any]
    ) -> List[Any]:
        """
        Perform targeted detection in a gap region.
        """
        from PIL import Image
        
        img = Image.open(image_path)
        width, height = img.size
        
        # Convert grid coordinates to image coordinates
        grid_h, grid_w = 20, 20
        cell_h = height / grid_h
        cell_w = width / grid_w
        
        # Define gap region with padding
        gy, gx = gap["grid_y"], gap["grid_x"]
        x1 = max(0, int((gx - 1) * cell_w))
        y1 = max(0, int((gy - 1) * cell_h))
        x2 = min(width, int((gx + 2) * cell_w))
        y2 = min(height, int((gy + 2) * cell_h))
        
        # Crop gap region
        gap_img = img.crop((x1, y1, x2, y2))
        gap_path = f"/tmp/gap_{gy}_{gx}.png"
        gap_img.save(gap_path)
        
        # Find nearby detections for context
        nearby = self._find_nearby_detections(
            existing_detections, (y1, x1, y2, x2), radius=200
        )
        
        # Determine which skill to use based on nearby context
        context = self._build_gap_context(nearby)
        
        # Try detection with appropriate skill
        new_detections = []
        
        # If near equipment, try instrument detection
        if any(d.category == "equipment" for d in nearby):
            if "instrument" in skills:
                dets = skills["instrument"].detect(
                    gap_path,
                    context=context
                )
                # Map back to original coordinates
                for det in dets:
                    ymin, xmin, ymax, xmax = det.bbox
                    det.bbox = (ymin + y1, xmin + x1, ymax + y1, xmax + x1)
                new_detections.extend(dets)
        
        # If near pipes, try valve detection
        if any(d.category in ["pipe", "pipeComponent"] for d in nearby):
            if "valve" in skills:
                dets = skills["valve"].detect(
                    gap_path,
                    context=context
                )
                for det in dets:
                    ymin, xmin, ymax, xmax = det.bbox
                    det.bbox = (ymin + y1, xmin + x1, ymax + y1, xmax + x1)
                new_detections.extend(dets)
        
        return new_detections
    
    def _find_nearby_detections(
        self,
        detections: List[Any],
        region: Tuple[int, int, int, int],
        radius: float
    ) -> List[Any]:
        """Find detections near a given region."""
        ry_min, rx_min, ry_max, rx_max = region
        r_center_y = (ry_min + ry_max) / 2
        r_center_x = (rx_min + rx_max) / 2
        
        nearby = []
        for det in detections:
            dy_min, dx_min, dy_max, dx_max = det.bbox
            d_center_y = (dy_min + dy_max) / 2
            d_center_x = (dx_min + dx_max) / 2
            
            distance = ((d_center_x - r_center_x) ** 2 + 
                       (d_center_y - r_center_y) ** 2) ** 0.5
            
            if distance < radius:
                nearby.append(det)
        
        return nearby
    
    def _build_gap_context(self, nearby_detections: List[Any]):
        """Build context for gap detection based on nearby items."""
        from pipeline.skills.base import SkillContext
        
        categories = {}
        for d in nearby_detections:
            categories[d.category] = categories.get(d.category, 0) + 1
        
        desc = f"Region near: {', '.join([f'{k}({v})' for k, v in categories.items()])}"
        
        return SkillContext(
            legend_examples=[],
            region_description=desc,
            neighbor_detections=nearby_detections,
            scale=1.0
        )
    
    def _merge_detection_rounds(
        self,
        existing: List[Any],
        new: List[Any],
        iou_threshold: float = 0.3
    ) -> List[Any]:
        """Merge new detections with existing, removing duplicates."""
        merged = list(existing)
        
        for new_det in new:
            is_duplicate = False
            for exist_det in merged:
                if self._calculate_iou(new_det.bbox, exist_det.bbox) > iou_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                merged.append(new_det)
        
        return merged
    
    def _calculate_iou(self, bbox1: tuple, bbox2: tuple) -> float:
        """Calculate Intersection over Union."""
        y1_min, x1_min, y1_max, x1_max = bbox1
        y2_min, x2_min, y2_max, x2_max = bbox2
        
        xi_min = max(x1_min, x2_min)
        yi_min = max(y1_min, y2_min)
        xi_max = min(x1_max, x2_max)
        yi_max = min(y1_max, y2_max)
        
        if xi_max <= xi_min or yi_max <= yi_min:
            return 0.0
        
        intersection = (xi_max - xi_min) * (yi_max - yi_min)
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
```

## 4. Confidence Scoring System

```python
# pipeline/confidence.py

from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import numpy as np

@dataclass
class ConfidenceFactors:
    """Breakdown of confidence components."""
    vlm_confidence: float
    legend_similarity: float
    size_plausibility: float
    context_coherence: float
    scale_agreement: float
    
    def weighted_score(self, weights: Dict[str, float] = None) -> float:
        """Calculate weighted confidence score."""
        if weights is None:
            weights = {
                'vlm_confidence': 0.30,
                'legend_similarity': 0.25,
                'size_plausibility': 0.20,
                'context_coherence': 0.15,
                'scale_agreement': 0.10
            }
        
        score = (
            self.vlm_confidence * weights['vlm_confidence'] +
            self.legend_similarity * weights['legend_similarity'] +
            self.size_plausibility * weights['size_plausibility'] +
            self.context_coherence * weights['context_coherence'] +
            self.scale_agreement * weights['scale_agreement']
        )
        
        return min(1.0, max(0.0, score))


class ConfidenceScorer:
    """Calculate multi-factor confidence scores for detections."""
    
    # Expected size ranges for different categories (as % of image)
    CATEGORY_SIZE_RANGES = {
        'valve': (0.005, 0.05),      # 0.5% to 5% of image
        'instrument': (0.003, 0.03), # 0.3% to 3%
        'equipment': (0.05, 0.40),   # 5% to 40%
        'nozzle': (0.002, 0.02),     # 0.2% to 2%
        'OPC': (0.005, 0.04),        # 0.5% to 4%
        'fitting': (0.002, 0.03),    # 0.2% to 3%
    }
    
    def __init__(self, legend_examples: List[Dict[str, Any]] = None):
        self.legend_examples = legend_examples or []
    
    def score_detection(
        self,
        detection: Any,
        all_detections: List[Any],
        image_size: Tuple[int, int],
        scale_results: Dict[float, List[Any]] = None
    ) -> Tuple[float, ConfidenceFactors]:
        """
        Calculate comprehensive confidence score.
        
        Returns:
            (final_score, factors)
        """
        img_width, img_height = image_size
        img_area = img_width * img_height
        
        # 1. VLM confidence (from detection)
        vlm_conf = getattr(detection, 'confidence', 0.5)
        
        # 2. Legend similarity
        legend_sim = self._calculate_legend_similarity(detection)
        
        # 3. Size plausibility
        size_plaus = self._calculate_size_plausibility(detection, img_area)
        
        # 4. Context coherence
        context_coh = self._calculate_context_coherence(detection, all_detections)
        
        # 5. Scale agreement
        scale_agr = self._calculate_scale_agreement(detection, scale_results)
        
        factors = ConfidenceFactors(
            vlm_confidence=vlm_conf,
            legend_similarity=legend_sim,
            size_plausibility=size_plaus,
            context_coherence=context_coh,
            scale_agreement=scale_agr
        )
        
        final_score = factors.weighted_score()
        
        return final_score, factors
    
    def _calculate_legend_similarity(self, detection: Any) -> float:
        """
        Compare detection to legend examples.
        Returns 0.0-1.0 similarity score.
        """
        if not self.legend_examples:
            return 0.5  # Neutral if no legend
        
        # Find matching legend example by name
        matching = None
        for ex in self.legend_examples:
            if self._names_match(detection.name, ex.get('name', '')):
                matching = ex
                break
        
        if matching is None:
            return 0.3  # Low confidence if no legend match
        
        # Check category consistency
        if detection.category == matching.get('category', ''):
            return 0.9
        
        return 0.6
    
    def _names_match(self, name1: str, name2: str) -> bool:
        """Check if two symbol names match."""
        n1 = name1.lower().replace(' ', '').replace('-', '')
        n2 = name2.lower().replace(' ', '').replace('-', '')
        
        # Exact match
        if n1 == n2:
            return True
        
        # One contains the other
        if n1 in n2 or n2 in n1:
            return True
        
        return False
    
    def _calculate_size_plausibility(
        self, 
        detection: Any, 
        img_area: float
    ) -> float:
        """
        Check if detection size is plausible for its category.
        """
        ymin, xmin, ymax, xmax = detection.bbox
        det_area = (ymax - ymin) * (xmax - xmin)
        det_ratio = det_area / img_area
        
        category = detection.category
        if category not in self.CATEGORY_SIZE_RANGES:
            return 0.5  # Unknown category
        
        min_ratio, max_ratio = self.CATEGORY_SIZE_RANGES[category]
        
        # Calculate how close to expected range
        if min_ratio <= det_ratio <= max_ratio:
            # Within range - high plausibility
            center = (min_ratio + max_ratio) / 2
            distance = abs(det_ratio - center) / (max_ratio - min_ratio)
            return 0.9 - distance * 0.3
        elif det_ratio < min_ratio:
            # Too small
            ratio = det_ratio / min_ratio
            return max(0.1, ratio * 0.5)
        else:
            # Too large
            ratio = max_ratio / det_ratio
            return max(0.1, ratio * 0.5)
    
    def _calculate_context_coherence(
        self, 
        detection: Any, 
        all_detections: List[Any]
    ) -> float:
        """
        Check if detection context is coherent.
        E.g., valves should be near pipes, instruments near equipment.
        """
        d_center = self._bbox_center(detection.bbox)
        category = detection.category
        
        # Find nearby detections
        nearby = self._find_nearby(d_center, all_detections, radius=100)
        
        if category == 'valve':
            # Valves should be near pipes
            has_pipe_nearby = any(
                n.category in ['pipe', 'pipeComponent'] for n in nearby
            )
            return 0.9 if has_pipe_nearby else 0.4
        
        elif category == 'instrument':
            # Instruments should be near equipment or pipes
            has_context = any(
                n.category in ['equipment', 'pipe', 'pipeComponent'] 
                for n in nearby
            )
            return 0.85 if has_context else 0.5
        
        elif category == 'nozzle':
            # Nozzles should be on equipment
            has_equipment = any(n.category == 'equipment' for n in nearby)
            return 0.9 if has_equipment else 0.3
        
        return 0.5
    
    def _calculate_scale_agreement(
        self, 
        detection: Any,
        scale_results: Dict[float, List[Any]]
    ) -> float:
        """
        Check if detection appears consistently across scales.
        """
        if not scale_results or len(scale_results) < 2:
            return 0.5  # No scale data
        
        # Count how many scales found this detection
        d_center = self._bbox_center(detection.bbox)
        scales_found = 0
        
        for scale, detections in scale_results.items():
            for det in detections:
                if det.name == detection.name:
                    det_center = self._bbox_center(det.bbox)
                    distance = ((d_center[0] - det_center[0]) ** 2 + 
                               (d_center[1] - det_center[1]) ** 2) ** 0.5
                    if distance < 50:  # Within 50 pixels
                        scales_found += 1
                        break
        
        # Agreement ratio
        total_scales = len(scale_results)
        agreement = scales_found / total_scales
        
        return 0.5 + agreement * 0.5
    
    def _bbox_center(self, bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
        """Get center of bbox."""
        ymin, xmin, ymax, xmax = bbox
        return ((xmin + xmax) / 2, (ymin + ymax) / 2)
    
    def _find_nearby(
        self, 
        center: Tuple[float, float], 
        detections: List[Any], 
        radius: float
    ) -> List[Any]:
        """Find detections near a point."""
        nearby = []
        cx, cy = center
        
        for det in detections:
            d_center = self._bbox_center(det.bbox)
            dx, dy = d_center
            distance = ((cx - dx) ** 2 + (cy - dy) ** 2) ** 0.5
            
            if distance < radius:
                nearby.append(det)
        
        return nearby


def filter_by_confidence(
    detections: List[Any],
    min_confidence: float = 0.5,
    top_k: int = None
) -> List[Any]:
    """
    Filter detections by confidence score.
    
    Args:
        detections: List of detections (must have 'confidence' attribute)
        min_confidence: Minimum confidence threshold
        top_k: If set, return only top k by confidence
        
    Returns:
        Filtered detection list
    """
    filtered = [d for d in detections if d.confidence >= min_confidence]
    
    # Sort by confidence descending
    filtered.sort(key=lambda d: d.confidence, reverse=True)
    
    if top_k:
        filtered = filtered[:top_k]
    
    return filtered
```

## 5. Integration: New Detection Pipeline

```python
# Example integration in main.py or pipeline/detection.py

class SkillBasedDetector:
    """
    New detection orchestrator using skill-based approach.
    """
    
    def __init__(self, vlm_client):
        self.vlm = vlm_client
        
        # Initialize skills
        from pipeline.skills import (
            ValveDetectionSkill,
            InstrumentDetectionSkill,
            EquipmentDetectionSkill
        )
        
        self.skills = {
            'valve': ValveDetectionSkill(vlm_client, "valve"),
            'instrument': InstrumentDetectionSkill(vlm_client, "instrument"),
            'equipment': EquipmentDetectionSkill(vlm_client, "equipment"),
            # ... more skills
        }
        
        # Initialize refinement
        from pipeline.iterative import DetectionRefiner
        self.refiner = DetectionRefiner(vlm_client)
        
        # Initialize confidence scoring
        from pipeline.confidence import ConfidenceScorer
        self.scorer = None  # Will be set after legend analysis
    
    def detect(
        self,
        main_image_path: str,
        legend_image_path: str
    ) -> List[Detection]:
        """
        Main detection pipeline.
        """
        # 1. Analyze legend to get examples
        legend_examples = self._analyze_legend(legend_image_path)
        
        # 2. Initialize confidence scorer with legend
        from pipeline.confidence import ConfidenceScorer
        self.scorer = ConfidenceScorer(legend_examples)
        
        # 3. Phase 1: Coarse detection by category
        coarse_detections = self._coarse_detection(main_image_path, legend_examples)
        
        # 4. Phase 2: Iterative refinement
        refined_detections = self.refiner.refine_detections(
            main_image_path,
            coarse_detections,
            self.skills,
            max_iterations=3
        )
        
        # 5. Calculate confidence scores
        scored_detections = self._score_detections(
            refined_detections, main_image_path
        )
        
        # 6. Filter by confidence
        from pipeline.confidence import filter_by_confidence
        final_detections = filter_by_confidence(
            scored_detections, 
            min_confidence=0.6
        )
        
        return final_detections
    
    def _analyze_legend(self, legend_image_path: str) -> List[Dict[str, Any]]:
        """Extract symbol examples from legend."""
        return self.vlm.analyze_legend_image(legend_image_path)
    
    def _coarse_detection(
        self, 
        image_path: str,
        legend_examples: List[Dict[str, Any]]
    ) -> List[Detection]:
        """
        First pass: Coarse detection by category.
        """
        from pipeline.skills.base import SkillContext
        
        all_detections = []
        
        # Create context with legend examples
        context = SkillContext(
            legend_examples=legend_examples,
            region_description="full drawing",
            neighbor_detections=[],
            scale=1.0
        )
        
        # Run each skill on full image
        for category, skill in self.skills.items():
            print(f"Running {category} detection...")
            detections = skill.detect(image_path, context=context)
            print(f"  Found {len(detections)} {category}s")
            all_detections.extend(detections)
        
        return all_detections
    
    def _score_detections(
        self,
        detections: List[Detection],
        image_path: str
    ) -> List[Detection]:
        """Calculate confidence scores for all detections."""
        from PIL import Image
        
        img = Image.open(image_path)
        
        for det in detections:
            score, factors = self.scorer.score_detection(
                det,
                detections,
                img.size
            )
            det.confidence = score
            det.metadata = {**det.metadata, 'confidence_factors': factors}
        
        return detections
```

---

## Summary of Key Improvements

| Aspect | Current | Proposed |
|--------|---------|----------|
| **Architecture** | Single VLM call | Skill-based modular system |
| **Orchestration** | Manual loops | LangGraph workflow with cycles |
| **Legend Usage** | Text description only | Actual symbol crops as few-shot |
| **Scale Handling** | Single scale | Multi-scale pyramid |
| **Coverage** | One pass | Iterative refinement with gap analysis |
| **Confidence** | VLM-reported only | Multi-factor scoring |
| **Prompts** | Fixed generic | Category-specific templates |
| **Post-processing** | Basic filtering | Smart deduplication + context coherence |

---

## 6. LangGraph Workflow Integration

### 6.1 Why LangGraph

LangGraph is recommended for workflow orchestration because:

1. **Native Cycle Support**: Perfect for iterative refinement loops (detect → analyze → redetect)
2. **Parallel Execution**: Run all detection skills simultaneously as graph nodes
3. **State Management**: Automatic tracking of complex detection state across iterations
4. **Observability**: Built-in tracing and visualization of execution flow
5. **Clean Abstraction**: Separates workflow logic from business logic (skills)

**Important**: Keep the existing `VLMClient` - LangGraph only orchestrates, doesn't replace API calls.

### 6.2 State Definition

```python
# pipeline/workflow/state.py

from typing import TypedDict, List, Dict, Any, Optional
from pipeline.skills.base import Detection

class DetectionState(TypedDict):
    """State tracked by LangGraph throughout detection workflow."""
    
    # Input
    image_path: str
    legend_image_path: str
    
    # Legend analysis results
    legend_examples: List[Dict[str, Any]]
    
    # Detection results
    detections: List[Detection]
    new_detections: List[Detection]  # From current iteration
    
    # Coverage analysis
    coverage_map: Optional[Any]  # numpy array
    gaps: List[Dict[str, Any]]
    
    # Iteration control
    iteration: int
    max_iterations: int
    should_continue: bool
    
    # Confidence scoring
    min_confidence: float
    
    # Metadata
    execution_trace: List[Dict[str, Any]]  # For debugging
```

### 6.3 Graph Definition

```python
# pipeline/workflow/graph.py

from langgraph.graph import StateGraph, END
from typing import Callable
from pipeline.workflow.state import DetectionState
from pipeline.workflow.nodes import (
    legend_analysis_node,
    parallel_skills_node,
    merge_detections_node,
    coverage_analysis_node,
    gap_detection_node,
    confidence_scoring_node,
    final_filter_node
)
from pipeline.workflow.edges import should_continue_edge

def build_detection_workflow(vlm_client) -> StateGraph:
    """
    Build the LangGraph workflow for P&ID detection.
    
    Args:
        vlm_client: Existing VLMClient instance
        
    Returns:
        Compiled LangGraph workflow
    """
    
    # Initialize workflow with state schema
    workflow = StateGraph(DetectionState)
    
    # Add nodes
    workflow.add_node("legend_analysis", legend_analysis_node)
    workflow.add_node("skills", lambda state: parallel_skills_node(state, vlm_client))
    workflow.add_node("merge", merge_detections_node)
    workflow.add_node("coverage", coverage_analysis_node)
    workflow.add_node("gap_detect", lambda state: gap_detection_node(state, vlm_client))
    workflow.add_node("score", lambda state: confidence_scoring_node(state, vlm_client))
    workflow.add_node("filter", final_filter_node)
    
    # Define edges
    workflow.set_entry_point("legend_analysis")
    workflow.add_edge("legend_analysis", "skills")
    workflow.add_edge("skills", "merge")
    workflow.add_edge("merge", "coverage")
    
    # Conditional edge for iteration
    workflow.add_conditional_edges(
        "coverage",
        should_continue_edge,
        {
            True: "gap_detect",   # Continue to gap detection
            False: "score"        # Move to final scoring
        }
    )
    
    # Gap detection feeds back to coverage check
    workflow.add_edge("gap_detect", "merge")
    
    # Final stages
    workflow.add_edge("score", "filter")
    workflow.add_edge("filter", END)
    
    return workflow.compile()
```

### 6.4 Node Implementations

```python
# pipeline/workflow/nodes.py

from typing import Dict, Any, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from pipeline.workflow.state import DetectionState
from pipeline.skills import (
    ValveDetectionSkill,
    InstrumentDetectionSkill,
    EquipmentDetectionSkill,
    OPCDetectionSkill,
    NozzleDetectionSkill
)
from pipeline.skills.base import SkillContext

def legend_analysis_node(state: DetectionState) -> Dict[str, Any]:
    """
    Node 1: Analyze legend image to extract symbol examples.
    """
    # This would use the existing VLMClient.analyze_legend_image()
    # For now, placeholder that would be implemented
    return {
        "legend_examples": [],  # Would be populated from VLM
        "iteration": 0,
        "detections": [],
        "execution_trace": [{"node": "legend_analysis", "status": "completed"}]
    }

def parallel_skills_node(state: DetectionState, vlm_client) -> Dict[str, Any]:
    """
    Node 2: Run all detection skills in parallel.
    """
    # Initialize skills with VLM client
    skills = {
        'valve': ValveDetectionSkill(vlm_client),
        'instrument': InstrumentDetectionSkill(vlm_client),
        'equipment': EquipmentDetectionSkill(vlm_client),
        'opc': OPCDetectionSkill(vlm_client),
        'nozzle': NozzleDetectionSkill(vlm_client),
    }
    
    # Build context
    context = SkillContext(
        legend_examples=state.get("legend_examples", []),
        region_description="full drawing",
        neighbor_detections=[],
        scale=1.0
    )
    
    # Run skills in parallel
    all_detections = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        # Submit all skill detection tasks
        future_to_skill = {
            executor.submit(
                skill.detect, 
                state["image_path"], 
                None, 
                context
            ): name 
            for name, skill in skills.items()
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_skill):
            skill_name = future_to_skill[future]
            try:
                detections = future.result()
                all_detections.extend(detections)
            except Exception as e:
                print(f"Skill {skill_name} failed: {e}")
    
    return {
        "new_detections": all_detections,
        "execution_trace": state.get("execution_trace", []) + [
            {"node": "skills", "detections_found": len(all_detections)}
        ]
    }

def merge_detections_node(state: DetectionState) -> Dict[str, Any]:
    """
    Node 3: Merge new detections with existing, remove duplicates.
    """
    existing = state.get("detections", [])
    new = state.get("new_detections", [])
    
    # Merge and deduplicate
    merged = merge_and_deduplicate(existing, new, iou_threshold=0.3)
    
    return {
        "detections": merged,
        "new_detections": []  # Clear after merge
    }

def coverage_analysis_node(state: DetectionState) -> Dict[str, Any]:
    """
    Node 4: Analyze detection coverage and identify gaps.
    """
    from PIL import Image
    import numpy as np
    
    img = Image.open(state["image_path"])
    width, height = img.size
    
    # Build coverage map
    grid_h, grid_w = 20, 20
    cell_h, cell_w = height / grid_h, width / grid_w
    coverage = np.zeros((grid_h, grid_w))
    
    for det in state.get("detections", []):
        ymin, xmin, ymax, xmax = det.bbox
        gy_min = max(0, min(int(ymin / cell_h), grid_h - 1))
        gx_min = max(0, min(int(xmin / cell_w), grid_w - 1))
        gy_max = max(0, min(int(ymax / cell_h) + 1, grid_h))
        gx_max = max(0, min(int(xmax / cell_w) + 1, grid_w))
        coverage[gy_min:gy_max, gx_min:gx_max] += 1
    
    # Identify gaps (low coverage regions)
    gaps = []
    for i in range(grid_h):
        for j in range(grid_w):
            if coverage[i, j] < 2:
                gaps.append({
                    "grid_y": i,
                    "grid_x": j,
                    "coverage": coverage[i, j],
                    "priority": 2 - coverage[i, j]
                })
    
    # Sort by priority
    gaps.sort(key=lambda g: g["coverage"])
    
    # Check if we should continue
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)
    should_continue = len(gaps) > 0 and iteration < max_iterations
    
    return {
        "coverage_map": coverage,
        "gaps": gaps,
        "should_continue": should_continue,
        "iteration": iteration + 1
    }

def gap_detection_node(state: DetectionState, vlm_client) -> Dict[str, Any]:
    """
    Node 5: Perform targeted detection in gap regions.
    """
    from PIL import Image
    
    img = Image.open(state["image_path"])
    width, height = img.size
    grid_h, grid_w = 20, 20
    cell_h, cell_w = height / grid_h, width / grid_w
    
    new_detections = []
    gaps = state.get("gaps", [])[:3]  # Top 3 gaps
    
    for gap in gaps:
        gy, gx = gap["grid_y"], gap["grid_x"]
        
        # Define region with padding
        x1 = max(0, int((gx - 1) * cell_w))
        y1 = max(0, int((gy - 1) * cell_h))
        x2 = min(width, int((gx + 2) * cell_w))
        y2 = min(height, int((gy + 2) * cell_h))
        
        # Crop and detect
        region = img.crop((x1, y1, x2, y2))
        # ... detection logic ...
        # Map back to original coordinates
        
    return {"new_detections": new_detections}

def confidence_scoring_node(state: DetectionState, vlm_client) -> Dict[str, Any]:
    """
    Node 6: Calculate confidence scores for all detections.
    """
    from PIL import Image
    from pipeline.confidence import ConfidenceScorer
    
    scorer = ConfidenceScorer(state.get("legend_examples", []))
    img = Image.open(state["image_path"])
    
    detections = state.get("detections", [])
    for det in detections:
        score, factors = scorer.score_detection(det, detections, img.size)
        det.confidence = score
        det.metadata = {**det.metadata, 'confidence_factors': factors}
    
    return {"detections": detections}

def final_filter_node(state: DetectionState) -> Dict[str, Any]:
    """
    Node 7: Filter detections by minimum confidence.
    """
    from pipeline.confidence import filter_by_confidence
    
    min_conf = state.get("min_confidence", 0.6)
    filtered = filter_by_confidence(
        state.get("detections", []),
        min_confidence=min_conf
    )
    
    return {
        "detections": filtered,
        "execution_trace": state.get("execution_trace", []) + [
            {"node": "final_filter", "final_count": len(filtered)}
        ]
    }

def merge_and_deduplicate(
    existing: List, 
    new: List, 
    iou_threshold: float
) -> List:
    """Helper: Merge detection lists and remove duplicates."""
    merged = list(existing)
    
    for new_det in new:
        is_duplicate = False
        for exist_det in merged:
            if calculate_iou(new_det.bbox, exist_det.bbox) > iou_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            merged.append(new_det)
    
    return merged

def calculate_iou(bbox1, bbox2) -> float:
    """Helper: Calculate Intersection over Union."""
    y1_min, x1_min, y1_max, x1_max = bbox1
    y2_min, x2_min, y2_max, x2_max = bbox2
    
    xi_min = max(x1_min, x2_min)
    yi_min = max(y1_min, y2_min)
    xi_max = min(x1_max, x2_max)
    yi_max = min(y1_max, y2_max)
    
    if xi_max <= xi_min or yi_max <= yi_min:
        return 0.0
    
    intersection = (xi_max - xi_min) * (yi_max - yi_min)
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0
```

### 6.5 Edge Conditions

```python
# pipeline/workflow/edges.py

from pipeline.workflow.state import DetectionState

def should_continue_edge(state: DetectionState) -> bool:
    """
    Decide whether to continue iteration or move to final scoring.
    
    Returns True if:
    - There are gaps to investigate
    - Haven't reached max iterations
    - Found new detections in previous iteration
    """
    gaps = state.get("gaps", [])
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)
    new_detections = state.get("new_detections", [])
    
    # Continue if we have gaps and iterations remaining
    has_gaps = len(gaps) > 0
    has_iterations_left = iteration < max_iterations
    found_new = len(new_detections) > 0
    
    return has_gaps and has_iterations_left and found_new
```

### 6.6 Usage Example

```python
# main.py integration

from pipeline.workflow.graph import build_detection_workflow
from pipeline.ai import VLMClient

def main():
    # Initialize VLM client (existing)
    vlm_client = VLMClient(timeout=120)
    
    # Build LangGraph workflow
    workflow = build_detection_workflow(vlm_client)
    
    # Initial state
    initial_state = {
        "image_path": "data/temp/main.png",
        "legend_image_path": "data/temp/legend.png",
        "max_iterations": 3,
        "min_confidence": 0.6,
        "iteration": 0,
        "detections": [],
        "execution_trace": []
    }
    
    # Execute workflow
    final_state = workflow.invoke(initial_state)
    
    # Get results
    detections = final_state["detections"]
    print(f"Total detections: {len(detections)}")
    print(f"Execution trace: {final_state['execution_trace']}")
    
    # Continue with rest of pipeline...
```

### 6.7 Benefits of LangGraph Approach

| Aspect | Without LangGraph | With LangGraph |
|--------|-------------------|----------------|
| **Iteration Logic** | Manual while loops | Declarative conditional edges |
| **Parallel Skills** | Manual ThreadPoolExecutor | Built-in parallel node execution |
| **State Tracking** | Custom state classes | TypedDict schema validation |
| **Debugging** | Custom logging | Visual graph execution traces |
| **Error Recovery** | Try-catch blocks per loop | Per-node error handling |
| **Extensibility** | Modify orchestration code | Add new nodes/edges declaratively |
| **Testing** | Integration tests only | Unit test individual nodes |

### 6.8 Dependencies

Add to `requirements.txt`:
```
langgraph>=0.0.50
```

**Note**: LangGraph is lightweight and only adds workflow orchestration - it doesn't replace your existing VLM client or API handling.