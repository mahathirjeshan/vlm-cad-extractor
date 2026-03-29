# Repository Summary

## Overview
This repository contains a functional Python pipeline for digitizing P&ID (Piping and Instrumentation Diagram) drawings. It converts DXF files into structured JSON data by combining:
1.  **Geometric Analysis**: Extracting raw lines, circles, and text from DXF files.
2.  **Vision Language Models (VLM)**: Using AI (e.g., Qwen-VL via OpenRouter) to semantically identify symbols and legends from rendered images of the drawing.

## Workflow
The pipeline, orchestrated by `main.py`, follows these steps:
1.  **Preprocessing (`pipeline.io`, `pipeline.render`)**: Converts DXF to image and extracts primitives.
2.  **Legend Feature Extraction (`pipeline.legend`)**: Uses VLM to understand the legend and build a symbol library.
3.  **Coarse Localization (`pipeline.ai`)**: Uses VLM to detect symbols (valves, equipment) in the main drawing.
4.  **Precise Coordinate Extraction (`pipeline.matching`, `pipeline.topology`)**:
    -   Maps VLM detections (bounding boxes) to precise CAD coordinates.
    -   Traces pipe runs by following connected lines on specific layers.
    -   Associates text labels with pipes and equipment.
5.  **Output Assembly (`pipeline.output`)**: detailed JSON structure representing the P&ID.
6.  **Verification (`pipeline.verify`, `pipeline.visualize`)**: Checks output against targets and visualizes results.

## Verification
I have verified the codebase by:
-   Installing dependencies (`ezdxf`, `matplotlib`, `openai`, etc.).
-   Creating a `tests/` directory with helper scripts.
-   Running a test script (`tests/test_pipeline.py`) that mocks the VLM interaction.
-   **Result**: The pipeline successfully loaded the DXF, extracted primitives, "detected" symbols (mocked), matched them to geometry, traced pipes, and generated output.

## Discrepancies & Notes
-   **`knowledge.md` vs Reality**: The `knowledge.md` file states the project is "Greenfield — specification only, no source code implemented yet". **This is incorrect.** The source code is fully implemented in `pipeline/` and `main.py`.
-   **Dependencies**: `knowledge.md` mentions `scikit-learn` for clustering. However, `requirements.txt` does not list it, and `pipeline/cluster.py` implements a custom DBSCAN-like algorithm, removing the need for `scikit-learn`.
-   **Environment**: You need to set `OPENROUTER_API_KEY` in a `.env` file to run the pipeline with actual AI capabilities.

## Key Files
-   `main.py`: Entry point.
-   `pipeline/ai.py`: Handles VLM API calls.
-   `pipeline/io.py`: DXF handling.
-   `pipeline/topology.py`: Geometric pipe tracing logic.
-   `tests/test_pipeline.py`: Unit test verifying the pipeline flow.
