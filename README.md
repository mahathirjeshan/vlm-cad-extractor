# AI-Driven P&ID Digitization Pipeline

This project implements an automated pipeline to digitize legacy P&ID (Piping and Instrumentation Diagram) drawings from DXF format into structured JSON data. It leverages Vision Language Models (VLMs) for semantic understanding and geometric analysis for precise coordinate extraction.

## Features

The pipeline follows a 6-step process:
1.  **Data Preprocessing**: Converts DXF drawings and legends into high-resolution images and extracts raw geometric primitives.
2.  **Legend Feature Extraction**: Analyzes the legend image using a VLM to build a symbol library with semantic metadata.
3.  **Coarse Localization**: Uses VLM to detect symbols (valves, equipment, instruments) in the main drawing based on the legend.
4.  **Precise Coordinate Extraction**: Maps VLM bounding boxes to precise CAD coordinates and traces pipe connectivity using graph algorithms.
5.  **Output Generation**: Assembles all extracted entities into a structured JSON format compatible with downstream engineering tools.
6.  **Verification**: Compares the predicted output against a target JSON (if available) and reconstructs a visual representation for validation.

## Prerequisites

-   Python 3.8+
-   An OpenAI-compatible API key (e.g., OpenRouter) for VLM access.
-   Dependencies listed in `requirements.txt`.

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd new-cad
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  Configure environment variables:
    Create a `.env` file in the root directory:
    ```env
    OPENROUTER_API_KEY=your_api_key_here
    AI_MODEL=qwen/qwen2.5-vl-72b-instruct  # or your preferred VLM
    ```

## Usage

Run the main pipeline script with the paths to your DXF drawing and legend:

```bash
python main.py --drawing path/to/drawing.dxf --legend path/to/legend.dxf --output data/output/result.json
```

### Arguments

-   `--drawing`: Path to the main P&ID drawing DXF file. (Required)
-   `--legend`: Path to the legend DXF file. (Required)
-   `--output`: Path to save the generated JSON output. (Default: `data/output/001_predicted.json`)
-   `--target`: Path to a target JSON file for verification comparison. (Optional)

## Project Structure

-   `main.py`: Main entry point orchestrating the 6-step pipeline.
-   `pipeline/`: Core logic modules.
    -   `io.py`: DXF file handling and geometric primitive extraction.
    -   `ai.py`: VLM interaction for legend analysis and symbol detection.
    -   `legend.py`: Symbol library management.
    -   `matching.py`: Coordinate mapping between VLM detections and CAD entities.
    -   `topology.py`: Pipe tracing and connectivity analysis.
    -   `output.py`: JSON schema generation.
    -   `verify.py`: Statistical verification of output.
    -   `visualize.py`: Visual reconstruction of the predicted P&ID.
-   `data/`: Directory for input data (DXF) and output results.

## Output

The pipeline generates:
1.  **JSON Data**: A structured file containing all detected pipes, equipment, valves, and their connectivity.
2.  **Visual Verification**: A PNG image (`data/temp/reconstructed_*.png`) overlaying the detected entities on the original drawing for visual inspection.

## Future Improvements

1.  **Enhanced Prompt Engineering**: Further optimize VLM prompts to handle complex symbol overlaps and reduce hallucination rates for rare components.
2.  **Parallel Processing**: Implement asynchronous VLM calls to speed up the analysis of large drawings with many symbols.
3.  **Robust Error Handling**: Add comprehensive error recovery for network timeouts and malformed API responses across all pipeline stages.
4.  **Configuration Management**: Move hardcoded parameters (thresholds, timeouts, model names) to a centralized YAML configuration file.
5.  **Unit Testing**: Expand test coverage for individual modules, especially geometric algorithms in `topology.py` and `matching.py`.
6.  **Advanced Visualization**: Improve the reconstruction module to render text labels, complex polyline paths, and detailed symbol geometries.

