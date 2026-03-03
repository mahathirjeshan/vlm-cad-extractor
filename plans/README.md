# VLM Detection Improvement Plan - Summary

## Overview

This directory contains comprehensive plans for improving the Vision Language Model (VLM) detection system for P&ID (Piping and Instrumentation Diagram) extraction.

**Framework Decision**: This plan recommends using **LangGraph** for workflow orchestration while keeping the existing `VLMClient` for API calls.

## Current State (Problems Identified)

**Input Images:**
- [`data/temp/main.png`](../data/temp/main.png): Complex P&ID with ~50-80+ symbols
- [`data/temp/legend.png`](../data/temp/legend.png): Symbol reference guide with 30+ symbol types

**Current Output:**
- [`data/output/vlm_findings.png`](../data/output/vlm_findings.png): Only 31 detections total
- Many valves, instruments, and fittings are missed
- Detection is inconsistent across the drawing

**Root Causes:**
1. **Single-pass detection** - One VLM call tries to detect everything
2. **No legend integration** - Legend symbols not used as examples
3. **Scale blindness** - Small symbols are missed
4. **No iterative refinement** - No mechanism to fill gaps
5. **Basic confidence** - Only VLM-reported confidence, no validation

---

## Proposed Solutions

### 1. Skill-Based Detection System
Create modular detection skills for each category:

| Skill | Purpose | Key Features |
|-------|---------|--------------|
| `ValveDetectionSkill` | Detect all valve types | Legend examples, name normalization |
| `InstrumentDetectionSkill` | Detect instruments | Circle detection, context awareness |
| `EquipmentDetectionSkill` | Detect equipment | Tag recognition, nozzle association |
| `OPCDetectionSkill` | Detect off-page connectors | Edge-focused detection |
| `NozzleDetectionSkill` | Detect equipment nozzles | Equipment-relative positioning |

**Benefits:**
- Modular, testable components
- Category-specific prompts
- Can add new skills without changing core

### 2. LangGraph Workflow Orchestration

Use **LangGraph** to manage the detection workflow as a state machine:

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any

class DetectionState(TypedDict):
    image_path: str
    legend_examples: List[Dict[str, Any]]
    detections: List[Detection]
    coverage_map: Any
    gaps: List[Dict[str, Any]]
    iteration: int
```

**Why LangGraph:**
- **Native cycle support**: Perfect for iterative refinement loops
- **Parallel execution**: Run all skills simultaneously as graph nodes
- **State management**: Automatic tracking of complex detection state
- **Observability**: Built-in tracing and visualization

**Workflow Graph:**
```
         ┌─────────────┐
         │    Start    │
         └──────┬──────┘
                ▼
 ┌─────────────────────────┐
 │  Parallel Skill Nodes   │  ← valve, instrument, equipment, OPC
 │     (all run together)  │
 └───────────┬─────────────┘
             ▼
     ┌───────────────┐
     │ Merge Results │
     └───────┬───────┘
             ▼
     ┌───────────────┐
     │ Coverage Check│
     └───────┬───────┘
        Yes /  \ No
            /    \
           ▼      ▼
     ┌────────┐  ┌─────────────┐
     │  End   │  │ Gap Analysis│
     └────────┘  └──────┬──────┘
                        ▼
                 ┌─────────────┐
                 │ Re-detect   │──→ (back to coverage check)
                 └─────────────┘
```

### 4. Multi-Scale Detection
Detect at multiple scales to catch both large and small symbols:

```
Scale 1.0: Full image → Large equipment
Scale 0.5: Half size → Medium valves
Scale 0.25: Quarter size → Small instruments
```

Uses sliding windows with overlap to avoid boundary artifacts.

### 5. Hierarchical Coarse-to-Fine
Two-pass strategy:
1. **Coarse pass**: Find equipment and major components
2. **Fine pass**: Detect valves, instruments in local regions

### 6. Few-Shot Learning from Legend
Extract actual symbol crops from legend and include them in prompts:

```python
legend_examples = [
    {"name": "Gate Valve", "crop": <image>, "description": "..."},
    {"name": "Globe Valve", "crop": <image>, "description": "..."},
    # ...
]
```

### 7. Iterative Refinement
Detect → Analyze Gaps → Re-detect → Validate

Coverage analysis identifies sparse regions for targeted re-detection.

### 8. Multi-Factor Confidence Scoring

```
Final Confidence = 
    0.30 × VLM Confidence +
    0.25 × Legend Similarity +
    0.20 × Size Plausibility +
    0.15 × Context Coherence +
    0.10 × Scale Agreement
```

### 9. Improved Prompts
Category-specific prompts with:
- Visual feature descriptions
- Size and orientation guidance
- Context awareness
- Negative examples

---

## Documents

| Document | Purpose |
|----------|---------|
| [`vlm-detection-improvement-plan.md`](vlm-detection-improvement-plan.md) | High-level architectural plan with diagrams |
| [`technical-spec-skills.md`](technical-spec-skills.md) | Detailed code-level implementation specs |
| [`README.md`](README.md) | This summary document |

---

## Expected Improvements

| Metric | Current | Expected |
|--------|---------|----------|
| Total Detections | 31 | 60-100+ |
| Valve Detection | 6 | 15-25 |
| Instrument Detection | 4 | 10-20 |
| Equipment Detection | 1 | 3-5 |
| Nozzle Detection | 10 | 15-25 |
| False Positive Rate | Unknown | <10% |
| Average Confidence | ~0.85 | >0.90 |

---

## Implementation Priority

### Phase 1 (High Impact, Low Effort)
1. Create skill base class and ValveDetectionSkill
2. Implement multi-scale detection framework
3. Add few-shot legend examples to prompts

### Phase 2 (High Impact, Medium Effort)
1. Implement remaining skills (instrument, equipment, OPC, nozzle)
2. Build iterative refinement system
3. Add confidence scoring

### Phase 3 (Medium Impact, Low Effort)
1. Optimize prompts based on results
2. Fine-tune confidence weights
3. Add visualization for confidence factors

---

## Key Design Principles

1. **No Local Geometric Changes** - All improvements at VLM/prompt level
2. **LangGraph Orchestration** - Use LangGraph for workflow management (cycles, parallel execution, state tracking)
3. **Keep VLMClient** - Existing API client is robust; LangGraph only orchestrates
4. **Modular Skills** - Each detection type is independent
5. **Legend-Driven** - Use legend as few-shot examples
6. **Iterative** - Multiple passes with feedback
7. **Confidence-Aware** - Quality scoring for filtering

---

## New Files to Create

```
pipeline/
  skills/
    __init__.py
    base.py              # DetectionSkill base class
    valve_skill.py       # ValveDetectionSkill
    instrument_skill.py
    equipment_skill.py
    opc_skill.py
    nozzle_skill.py
  workflow/              # LangGraph workflow definitions
    __init__.py
    graph.py             # Main DetectionState graph definition
    nodes.py             # Node implementations (skills_node, coverage_node, etc.)
    edges.py             # Conditional edge logic
  multiscale.py          # ScalePyramid, SlidingWindowDetector
  iterative.py           # DetectionRefiner (optional - may use LangGraph instead)
  confidence.py          # ConfidenceScorer
```

### LangGraph Integration Approach

```python
# pipeline/workflow/graph.py
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict, Any
from pipeline.skills import ValveDetectionSkill, InstrumentDetectionSkill, ...

class DetectionState(TypedDict):
    image_path: str
    legend_examples: List[Dict[str, Any]]
    detections: List[Detection]
    coverage_map: Any
    gaps: List[Dict[str, Any]]
    iteration: int
    max_iterations: int

def build_detection_graph(vlm_client) -> StateGraph:
    # Initialize skills
    skills = {
        'valve': ValveDetectionSkill(vlm_client),
        'instrument': InstrumentDetectionSkill(vlm_client),
        'equipment': EquipmentDetectionSkill(vlm_client),
        'opc': OPCDetectionSkill(vlm_client),
    }
    
    # Build graph
    workflow = StateGraph(DetectionState)
    
    # Add nodes
    workflow.add_node("skills", lambda state: run_skills_parallel(state, skills))
    workflow.add_node("merge", merge_detections_node)
    workflow.add_node("coverage", coverage_analysis_node)
    workflow.add_node("gap_detect", gap_detection_node)
    
    # Add edges
    workflow.set_entry_point("skills")
    workflow.add_edge("skills", "merge")
    workflow.add_edge("merge", "coverage")
    workflow.add_conditional_edges(
        "coverage",
        should_continue,
        {True: "gap_detect", False: END}
    )
    workflow.add_edge("gap_detect", "coverage")
    
    return workflow.compile()
```

## Files to Modify

```
pipeline/ai.py        # Integrate skill system
main.py               # Orchestrate new pipeline
pipeline/visualize.py # Add confidence visualization
```

---

## Questions for Review

1. **Skill Granularity**: Should we have one skill per category or sub-categories (e.g., separate skills for different valve types)?

2. **Scale Levels**: Are 3 scales (1.0, 0.5, 0.25) sufficient, or do we need more granular scales?

3. **Iteration Count**: Is 3 iterations for refinement enough, or should it be adaptive based on gap coverage?

4. **Confidence Thresholds**: Is 0.6 minimum confidence appropriate, or should it vary by category?

5. **VLM Token Budget**: Including legend crops in prompts increases token usage - should we limit to top N most relevant examples?