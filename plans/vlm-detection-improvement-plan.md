# VLM Detection Improvement Plan

## Executive Summary

This plan outlines architectural improvements to the Vision Language Model (VLM) detection system for P&ID (Piping and Instrumentation Diagram) extraction. The goal is to significantly improve detection coverage and accuracy **without** modifying local geometric processing.

## Current State Analysis

### Input Images
- **main.png**: Complex P&ID with ~50-80+ symbols including valves, equipment, instruments, OPCs, nozzles
- **legend.png**: Symbol reference guide with 30+ distinct symbol types

### Current Output (vlm_findings.png)
- Total detections: 31
- Breakdown:
  - OPC: 10 items
  - Nozzle: 10 items  
  - Valve: 6 items (many missed)
  - Instrument: 4 items (under-detected)
  - Equipment: 1 item (heat exchanger only)

### Key Limitations Identified

1. **Single-Pass Detection**: One VLM call tries to detect everything simultaneously
2. **Scale Blindness**: Small symbols (valves, instruments) are missed while larger ones are found
3. **No Legend Integration**: Legend symbols aren't used as few-shot examples
4. **Fixed Prompt**: No adaptive or iterative prompting strategy
5. **No Confidence Filtering**: All detections treated equally regardless of quality
6. **No Verification**: No second-pass to verify or complete partial detections

---

## Proposed Improvements

### 1. Skill-Based Detection System

Create reusable "skills" that the VLM can apply for different detection tasks:

```
┌─────────────────────────────────────────────────────────────┐
│                    Skill Registry                           │
├─────────────────────────────────────────────────────────────┤
│  Skill: VALVE_DETECTION                                     │
│  - Input: Image region + legend valve examples              │
│  - Output: Valve locations with types                       │
│  - Examples: Gate, Globe, Ball, Butterfly, Check            │
├─────────────────────────────────────────────────────────────┤
│  Skill: INSTRUMENT_DETECTION                                │
│  - Input: Image region + instrument legend examples         │
│  - Output: Instrument circles with connections              │
│  - Examples: Pressure, Temperature, Flow gauges             │
├─────────────────────────────────────────────────────────────┤
│  Skill: EQUIPMENT_DETECTION                                 │
│  - Input: Image region                                      │
│  - Output: Equipment boundaries with tags                   │
│  - Examples: Heat Exchanger, Column, Vessel                 │
├─────────────────────────────────────────────────────────────┤
│  Skill: OPC_DETECTION                                       │
│  - Input: Edge regions of drawing                           │
│  - Output: Arrow labels and directions                      │
├─────────────────────────────────────────────────────────────┤
│  Skill: NOZZLE_DETECTION                                    │
│  - Input: Regions near equipment                            │
│  - Output: Nozzle positions and labels (-A, -B, -C, -D)     │
└─────────────────────────────────────────────────────────────┘
```

**Benefits:**
- Modular, testable detection components
- Each skill can have optimized prompts
- Legend examples directly fed as few-shot context
- Skills can be called multiple times on different regions

### 2. Multi-Scale Detection Strategy

Instead of one full-image detection, use a sliding window approach:

```
Step 1: Grid Division
┌─────┬─────┬─────┐
│  A  │  B  │  C  │   Divide image into overlapping
├─────┼─────┼─────┤   regions (e.g., 3x3 grid with
│  D  │  E  │  F  │   20% overlap between cells)
├─────┼─────┼─────┤
│  G  │  H  │  I  │
└─────┴─────┴─────┘

Step 2: Scale Pyramids
For each cell, detect at multiple scales:
- Scale 1: Full cell (for large equipment)
- Scale 2: Half cell (for medium valves)
- Scale 3: Quarter cell (for small instruments)

Step 3: Merge & Deduplicate
- Combine detections from all cells and scales
- Remove duplicates using IoU (Intersection over Union) threshold
- Keep highest confidence detection for overlapping boxes
```

**Benefits:**
- Smaller regions = better focus on local details
- Multiple scales = catch both large and small symbols
- Overlapping cells = avoid boundary artifacts

### 3. Hierarchical Coarse-to-Fine Detection

Two-pass detection strategy:

```
Pass 1: Coarse Detection (Fast)
┌─────────────────────────────────────────┐
│ VLM Task: "Find all equipment and       │
│ major components. Ignore small items."  │
│                                         │
│ Output: ~10-15 rough regions            │
│ [Equipment boundary boxes]              │
└─────────────────────────────────────────┘
                    │
                    ▼
Pass 2: Fine Detection (Detailed)
┌─────────────────────────────────────────┐
│ For each equipment region:              │
│   - Crop to region + padding            │
│   - Detect: valves, instruments,        │
│     nozzles in this local context       │
│                                         │
│ For each pipe run region:               │
│   - Detect: valves along the pipe       │
│   - Detect: fittings (tees, elbows)     │
└─────────────────────────────────────────┘
```

**Benefits:**
- First pass provides context and regions of interest
- Second pass can focus on smaller details
- Reduces cognitive load per VLM call

### 4. Few-Shot Learning from Legend

Extract actual legend symbol crops and use them as examples:

```python
# Step 1: Extract symbol crops from legend image
legend_symbols = [
    {"name": "Gate Valve", "bbox": [100, 200, 150, 250], "crop": <image>},
    {"name": "Globe Valve", "bbox": [100, 300, 150, 350], "crop": <image>},
    {"name": "Butterfly Valve", "bbox": [100, 400, 150, 450], "crop": <image>},
    # ... etc
]

# Step 2: Include crops in VLM prompt as examples
prompt = f"""
Here are reference examples of valve symbols from the legend:
[Image 1: Gate Valve] [Image 2: Globe Valve] [Image 3: Butterfly Valve]

Now find ALL instances of these exact symbols in the main drawing.
Look specifically for:
- The same geometric patterns
- Similar proportions
- Same visual style
"""
```

**Benefits:**
- VLM sees actual symbol appearance, not just descriptions
- More accurate matching to drawing-specific symbols
- Adapts to different drawing styles automatically

### 5. Iterative Refinement System

Detect → Verify → Complete cycle:

```
Round 1: Initial Detection
┌──────────────────────────────────────┐
│ Detect all symbols at once           │
│ Result: 31 detections (partial)      │
└──────────────────────────────────────┘
           │
           ▼
Round 2: Coverage Analysis
┌──────────────────────────────────────┐
│ Analyze detection density map        │
│ Identify sparse regions              │
│ "Region D has only 2 detections      │
│  but visually appears dense"         │
└──────────────────────────────────────┘
           │
           ▼
Round 3: Targeted Re-detection
┌──────────────────────────────────────┐
│ Re-scan sparse regions with focused  │
│ prompts: "Look carefully for small   │
│ instrument circles in this region"   │
│ Result: +15 additional detections    │
└──────────────────────────────────────┘
           │
           ▼
Round 4: Cross-Validation
┌──────────────────────────────────────┐
│ Check for consistency:               │
│ - Pipes should have valves           │
│ - Equipment should have nozzles      │
│ - Missing expected components?       │
└──────────────────────────────────────┘
```

**Benefits:**
- Self-correcting system
- Discovers missed items in subsequent passes
- Validates detection consistency

### 6. Confidence Scoring & Filtering

Implement multi-factor confidence scoring:

```python
def calculate_confidence_factors(detection):
    """
    Calculate confidence based on multiple signals:
    """
    factors = {
        # 1. VLM reported confidence
        'vlm_confidence': detection.get('confidence', 0.5),
        
        # 2. Legend match similarity (if using few-shot)
        'legend_similarity': compare_to_legend_crop(detection),
        
        # 3. Geometric plausibility
        'size_plausible': is_size_reasonable_for_category(
            detection['category'], 
            detection['bbox']
        ),
        
        # 4. Context coherence
        'context_match': check_context_consistency(
            detection,
            nearby_detections
        ),
        
        # 5. Multi-scale agreement
        'scale_agreement': check_detection_across_scales(
            detection,
            scale_pyramid_results
        )
    }
    
    # Weighted combination
    weights = {
        'vlm_confidence': 0.3,
        'legend_similarity': 0.25,
        'size_plausible': 0.2,
        'context_match': 0.15,
        'scale_agreement': 0.1
    }
    
    final_confidence = sum(
        factors[k] * weights[k] for k in weights
    )
    
    return final_confidence, factors
```

**Benefits:**
- Filters out false positives
- Ranks detections by quality
- Provides explainable confidence scores

### 7. Prompt Engineering Improvements

#### Current Prompt Issues:
- Too broad: "Find EVERY instance"
- No negative examples
- No detection strategy guidance
- Single pass expectation

#### Improved Prompt Structure:

```python
DETECTION_PROMPT_TEMPLATE = """
/no_think

## Task: {task_name}
Detect {target_category} symbols in this P&ID drawing region.

## Reference Examples (from Legend):
{legend_examples}

## Detection Strategy:
1. First, identify all regions containing {target_category}
2. For each region, carefully examine edges and details
3. Look for these specific visual features:
   {visual_features}
4. Pay special attention to:
   - Size: {size_guidance}
   - Orientation: {orientation_guidance}
   - Context: {context_guidance}

## Expected Symbols:
{symbol_list}

## Output Format:
Return JSON array with fields:
- "name": exact symbol name from list above
- "bbox": [ymin, xmin, ymax, xmax] normalized 0-1000
- "confidence": 0.0-1.0
- "direction": orientation if applicable

## Important:
- Be thorough - check the entire region
- If uncertain, include with lower confidence
- Do not guess symbol types - use exact names from list
- Return empty array [] if none found

## Region Context:
This is {region_description}.
Neighboring detections: {neighbor_context}
"""
```

### 8. Smart Region of Interest (ROI) Detection

Use visual saliency to guide detection:

```python
def detect_regions_of_interest(image_path):
    """
    Pre-analyze image to find high-activity regions
    """
    # Use simple CV techniques (no complex geometry):
    # - High edge density = likely symbol area
    # - Color clustering = different component types
    # - Text density = equipment/valve labels nearby
    
    rois = [
        {"bbox": [y1, x1, y2, x2], "type": "high_density", "priority": 1},
        {"bbox": [y3, x3, y4, x4], "type": "equipment_region", "priority": 2},
        # ...
    ]
    
    # Sort ROIs by priority and detection density
    return sorted_rois
```

**Benefits:**
- Focus VLM attention on important areas
- Skip empty/background regions
- Prioritize by symbol density

---

## Implementation Architecture

```mermaid
flowchart TB
    subgraph Input
        A[Main Drawing Image]
        B[Legend Image]
    end
    
    subgraph SkillRegistry["Skill Registry"]
        S1[Valve Detection Skill]
        S2[Instrument Detection Skill]
        S3[Equipment Detection Skill]
        S4[OPC Detection Skill]
        S5[Nozzle Detection Skill]
    end
    
    subgraph Preprocessing
        P1[Extract Legend Examples]
        P2[Detect ROIs]
        P3[Build Scale Pyramid]
    end
    
    subgraph DetectionPipeline["Multi-Pass Detection"]
        D1[Pass 1: Coarse Detection]
        D2[Pass 2: Fine Regional Detection]
        D3[Pass 3: Targeted Gap Filling]
    end
    
    subgraph Postprocessing
        M1[Merge Detections]
        M2[Deduplicate]
        M3[Confidence Scoring]
        M4[Cross-Validation]
    end
    
    subgraph Output
        O1[Filtered Detections]
        O2[Confidence Report]
    end
    
    A --> P2
    B --> P1
    A --> P3
    
    P1 --> SkillRegistry
    P2 --> D1
    P3 --> D2
    
    S1 --> D1
    S2 --> D1
    S3 --> D1
    S4 --> D1
    S5 --> D1
    
    D1 --> D2
    D2 --> D3
    D3 --> M1
    
    M1 --> M2
    M2 --> M3
    M3 --> M4
    M4 --> O1
    M4 --> O2
```

---

## Implementation Phases

### Phase 1: Skill System Foundation
- [ ] Create Skill base class and registry
- [ ] Implement ValveDetectionSkill with legend examples
- [ ] Implement InstrumentDetectionSkill
- [ ] Add skill selection logic based on detection goals

### Phase 2: Multi-Scale Detection
- [ ] Implement image pyramid generation
- [ ] Add sliding window detection with overlap handling
- [ ] Create detection merge and deduplication logic

### Phase 3: Iterative Refinement
- [ ] Implement coverage analysis (detection density map)
- [ ] Add targeted re-detection for sparse regions
- [ ] Create cross-validation consistency checks

### Phase 4: Confidence System
- [ ] Implement multi-factor confidence scoring
- [ ] Add legend similarity comparison
- [ ] Create confidence-based filtering

### Phase 5: Prompt Optimization
- [ ] Design category-specific prompt templates
- [ ] Add negative example handling
- [ ] Implement context-aware prompting

---

## Expected Improvements

| Metric | Current | Expected (After) |
|--------|---------|------------------|
| Total Detections | 31 | 60-100+ |
| Valve Detection | 6 | 15-25 |
| Instrument Detection | 4 | 10-20 |
| Equipment Detection | 1 | 3-5 |
| Nozzle Detection | 10 | 15-25 |
| False Positive Rate | Unknown | <10% |
| Average Confidence | ~0.85 | >0.90 |

---

## Files to Create/Modify

### New Files:
1. `pipeline/skills/base.py` - Skill base classes
2. `pipeline/skills/valve_skill.py` - Valve detection skill
3. `pipeline/skills/instrument_skill.py` - Instrument detection skill
4. `pipeline/skills/equipment_skill.py` - Equipment detection skill
5. `pipeline/multiscale.py` - Multi-scale detection framework
6. `pipeline/iterative.py` - Iterative refinement system
7. `pipeline/confidence.py` - Confidence scoring system

### Modified Files:
1. `pipeline/ai.py` - Integrate skill system, add multi-pass detection
2. `pipeline/visualize.py` - Add confidence visualization
3. `main.py` - Orchestrate new detection pipeline

---

## Key Design Principles

1. **No Local Geometric Changes**: All improvements are at the VLM/prompt level
2. **Modular Skills**: Each detection type is a reusable skill
3. **Legend-Driven**: Use legend examples as few-shot context
4. **Iterative**: Multiple passes with feedback
5. **Confidence-Aware**: Quality scoring for all detections
6. **Scalable**: Can add new skills without changing core logic