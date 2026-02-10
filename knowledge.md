# AI-Driven CAD Export Pipeline

## What This Is
A Python pipeline that extracts geometric primitives and symbol instances from architectural/P&ID CAD drawings (DXF) into structured JSON. Uses a Vision Language Model (VLM) for semantic understanding and DBSCAN clustering for precise geometric localization.

## Project Status
**Greenfield** — specification only, no source code implemented yet.

## Project Structure
```
main.py                  # Orchestrator (planned)
pipeline/
  io.py                  # DXF loading + JSON export
  render.py              # DXF → raster image (matplotlib)
  cluster.py             # DBSCAN geometric clustering
  ai.py                  # VLM client (legend extraction, symbol detection)
data/
  raw/                   # Input DXF/DWG files (001.dwg, 001_data.dxf, 001_legend.dxf, etc.)
  output/                # Pipeline JSON output
.env                     # API keys (OpenAI/OpenRouter)
```

## Tech Stack
- **Python 3.10+** (system has 3.12.3)
- **ezdxf** — DXF parsing
- **matplotlib + ezdxf.addons.drawing** — DXF-to-image rendering
- **openai SDK** — VLM calls (OpenRouter/OpenAI compatible, e.g. Qwen-VL, GPT-4o)
- **scikit-learn** — DBSCAN clustering

## Commands
```bash
# Environment setup
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install ezdxf matplotlib openai scikit-learn

# Run pipeline (planned)
python3 main.py --drawing data/raw/001_data.dxf --legend data/raw/001_legend.dxf
```

## Key Data Models
- **DrawingPrimitives** — Lines, Arcs, Circles, Polylines, Texts extracted from DXF
- **Detection** — AI result with symbol_name, bbox (normalized), confidence
- **PipeComponent** — Final output: symbol name, precise CAD coordinates, constituent primitive IDs, rotation

## Pipeline Flow
1. Load DXF → extract primitives
2. Render DXF to high-res image
3. **Legend**: cluster primitives + VLM identifies symbol names → map names to clusters
4. **Main Drawing**: VLM locates symbol instances + cluster primitives → match AI bboxes to nearest cluster centroids for precise CAD coords
5. Export JSON

## Conventions & Notes
- Use `python3 -m pip` (no standalone `pip3`)
- API keys live in `.env`
- Coordinate normalization: AI bboxes are normalized (0–1000 or 0–1), must be mapped back to CAD coordinate space
- DWG files are reference copies; pipeline works with DXF
