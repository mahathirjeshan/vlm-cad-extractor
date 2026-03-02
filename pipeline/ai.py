import hashlib
import re
import os
import base64
import json
import time
from typing import List, Dict, Any, Optional
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

MAX_RETRIES = 5
CACHE_DIR = os.path.join("data", "temp", "vlm_cache")


class VLMClient:
    def __init__(self):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.model = os.getenv("AI_MODEL", "qwen/qwen3-vl-32b-instruct")
        self.base_url = "https://openrouter.ai/api/v1"

        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment variables")

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
        )
        os.makedirs(CACHE_DIR, exist_ok=True)

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _clean_json(self, content: str) -> str:
        """
        Extract and fix JSON from VLM response.
        Handles common VLM JSON output issues like missing commas and double braces.
        """
        # Remove markdown code fences
        content = re.sub(r"```json\s*", "", content)
        content = re.sub(r"```\s*", "", content)

        start_curly = content.find("{")
        start_bracket = content.find("[")

        if start_curly == -1:
            start = start_bracket
        elif start_bracket == -1:
            start = start_curly
        else:
            start = min(start_curly, start_bracket)

        end_curly = content.rfind("}")
        end_bracket = content.rfind("]")
        end = max(end_curly, end_bracket)

        if start != -1 and end != -1:
            content = content[start : end + 1]

        # Fix common VLM JSON issues
        # 1. Remove double braces {{ }} (Python format string syntax, not JSON)
        content = content.replace("{{", "{")
        content = content.replace("}}", "}")

        # 2. Fix missing commas between objects in arrays
        content = re.sub(r"\}\s+\{", "}, {", content)

        # 3. Fix trailing commas before closing bracket (e.g., "},]" -> "}]")
        content = re.sub(r",\s*\]", "]", content)

        # 4. Fix malformed numeric keys like "0": instead of "geometric_description":
        # This happens in legend JSON when VLM outputs partial field names
        # Only match when it looks like a description (contains geometric terms)
        content = re.sub(
            r'"(\d+)":\s*"(Two|A\s|Three|Four|Diamond|Circle|Triangle|Rectangle|Line|Small|Large|Vertical|Horizontal)',
            r'"geometric_description": "\2',
            content
        )

        # 5. Fix malformed "label": "geometric_description": pattern (legend specific)
        # VLM merges these fields when it confuses label with geometric_description
        content = re.sub(
            r'"label":\s*"geometric_description":',
            '"geometric_description":',
            content
        )

        # 6. Fix nested bbox objects: "bbox": {"bbox": [...], ...} -> "bbox": [...], ...
        content = re.sub(
            r'"bbox":\s*\{\s*"bbox":\s*(\[[^\]]+\])\s*,\s*"label":\s*"([^"]*)"\s*\}',
            r'"bbox": \1, "label": "\2"',
            content
        )

        # 7. Fix malformed "label": "confidence": pattern (main drawing specific)
        # Only when followed by a numeric confidence value
        content = re.sub(
            r'"label":\s*"confidence":\s*(0\.\d+|1\.0|1)',
            r'"confidence": \1',
            content
        )

        # 8. Fix incomplete bbox arrays with only 2 values (main drawing specific)
        # Only when followed by label or confidence fields (main drawing markers)
        content = re.sub(
            r'"bbox":\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*,\s*"(label|confidence)"',
            r'"bbox": [\1, \2, \1, \2], "\3"',
            content
        )

        return content.strip()

    def _call_vlm(self, prompt: str, image_path: str, max_tokens: int = 4096) -> str:
        base64_image = self._encode_image(image_path)
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    def _cache_key(self, prompt: str, image_path: str) -> str:
        h = hashlib.sha256()
        h.update(prompt.encode())
        h.update(os.path.basename(image_path).encode())
        h.update(self.model.encode())
        if os.path.exists(image_path):
            h.update(str(os.path.getmtime(image_path)).encode())
        return h.hexdigest()[:16]

    def _load_cache(self, key: str) -> Any:
        path = os.path.join(CACHE_DIR, f"{key}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                print(f"  Using cached VLM response ({key}).")
                return json.load(f)
        return None

    def _save_cache(self, key: str, data: Any) -> None:
        path = os.path.join(CACHE_DIR, f"{key}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _call_vlm_json(
        self, prompt: str, image_path: str, max_tokens: int = 4096,
        fallback: Any = None,
    ) -> Any:
        cache_key = self._cache_key(prompt, image_path)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return cached

        raw = ""
        for attempt in range(1 + MAX_RETRIES):
            try:
                raw = self._call_vlm(prompt, image_path, max_tokens)

                cleaned = self._clean_json(raw)
                # dumps a preview of the cleaned JSON in a json file for debugging
                debug_path = os.path.join(CACHE_DIR, f"debug_{cache_key}.json")
                with open(debug_path, "w", encoding="utf-8") as f:
                    f.write(cleaned)

                result = json.loads(cleaned)
                self._save_cache(cache_key, result)
                return result
            except Exception as exc:
                wait = 2 ** attempt
                print(f"  VLM attempt {attempt + 1} failed: {exc}")
                if attempt < MAX_RETRIES:
                    print(f"  Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    if raw:
                        print(f"  Raw VLM output: {raw[:500]}")
                    if fallback is not None:
                        print("  Using fallback value.")
                        return fallback
                    raise

    # ------------------------------------------------------------------
    # Step 2 – Legend analysis
    # ------------------------------------------------------------------

    def analyze_legend_image(self, image_path: str) -> List[Dict[str, Any]]:
        prompt = """/no_think
Analyze this P&ID (Piping and Instrumentation Diagram) legend image carefully.
Identify EVERY distinct symbol shown. This is a Chinese industrial P&ID legend.

For each symbol return a JSON object with these fields:
- "name": English name of the symbol (e.g. "Globe Valve", "Gate Valve", "Cap", "Spectacle Blind", "Reducer", "Heat Exchanger", "Column", "Pump")
- "sym_path": SmartPlant P&ID style path, using these conventions:
    Valves: "Piping\\Valves\\2 Way Common\\{name}.sym" (e.g. Globe Valve, Gate Valve, Ball Valve, Butterfly Valve, Check Valve)
    Fittings: "Piping\\Fittings\\End Components\\{name}.sym" (e.g. Cap(1), Flange)
    Spectacle blanks: "Piping\\Fittings\\Spectacle Blanks and Spacers\\{name}.sym" (e.g. Blank Closed Spectacle)
    Equipment: "Equipment\\{type}\\{name}.sym"
    Instruments: "Instrumentation\\{name}.sym"
- "category": one of "valve", "fitting", "equipment", "instrument", "reducer", "other"
- "bbox": bounding box [ymin, xmin, ymax, xmax] with coordinates normalised 0-1000 relative to image dimensions
- "geometric_description": brief description of the symbol geometry (e.g. "two triangles meeting at a point with horizontal line through center", "small circle with horizontal lines on both sides")

Return ONLY a valid JSON array. No markdown fences, no comments, no trailing commas.
Example: [{"name":"Globe Valve","sym_path":"Piping\\\\Valves\\\\2 Way Common\\\\Globe Valve.sym","category":"valve","bbox":[100,200,150,280],"geometric_description":"two triangles with circle overlay"}]

IMPORTANT: Do not return markdown code fences or comments. Only return the JSON array AND ensure it is valid JSON with commas between objects.
"""
        print("  Calling VLM for legend analysis...")
        data = self._call_vlm_json(prompt, image_path, max_tokens=4096, fallback=[])
        if isinstance(data, dict):
            data = data.get("symbols", data.get("detections", []))
        print(f"  VLM returned {len(data)} legend symbols.")
        return data

    # ------------------------------------------------------------------
    # Step 3 – Coarse symbol detection in main drawing
    # ------------------------------------------------------------------

    def detect_symbols(
        self, image_path: str, legend_features: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        symbol_list = ""
        for name, info in legend_features.items():
            desc = info.get("geometric_description", "")
            cat = info.get("category", "")
            symbol_list += f'  - "{name}" ({cat}): {desc}\n'

        prompt = f"""/no_think
You are analyzing a P&ID (Piping and Instrumentation Diagram) main drawing image.

KNOWN SYMBOLS FROM LEGEND:
{symbol_list}

TASK: Find EVERY instance of the above symbols in this drawing. Also identify:
1. All valve instances (globe, gate, ball, butterfly, check valves)
2. All pipe fittings (caps, flanges, reducers, spectacle blanks/blinds)
3. All equipment items (vessels, columns, heat exchangers, pumps, tanks)
4. All instruments and instrument connections
5. All Off-Page Connectors (OPC) - typically arrows at drawing edges with labels
6. All nozzle connections on equipment

For each detected entity, return a JSON object.
Enforce STRICT JSON syntax. Ensure every object is separated by a comma.
Do not convert brackets to parentheses. Do not add comments.

Return fields:
- "name": symbol name matching the legend (e.g. "Globe Valve", "Gate Valve", "Cap")
- "category": one of "valve", "fitting", "equipment", "instrument", "OPC", "nozzle", "reducer", "other"
- "bbox": [ymin, xmin, ymax, xmax] normalised 0-1000
- "confidence": 0.0 to 1.0
- "direction": orientation - one of "Left", "Right", "Top", "Bottom", "Horizontal", "Vertical" or null

Return ONLY a single valid JSON array containing these objects.
Example:
[
  {{"name": "Valve", "category": "valve", "bbox": [100, 200, 150, 250], "confidence": 0.95, "direction": "Horizontal"}},
  {{"name": "Pump", "category": "equipment", "bbox": [500, 600, 600, 700], "confidence": 0.99, "direction": null}}
]

IMPORTANT: Do not return markdown code fences or comments. Only return the JSON array AND ensure it is valid JSON with commas between objects.
"""
        print("  Calling VLM for main drawing symbol detection...")
        data = self._call_vlm_json(prompt, image_path, max_tokens=4096, fallback=[])
        if isinstance(data, dict):
            data = data.get("detections", data.get("symbols", []))
        print(f"  VLM returned {len(data)} symbol detections.")
        return data

    # ------------------------------------------------------------------
    # Step 3b – Pipe runs, text labels, OPCs, connectivity
    # ------------------------------------------------------------------

    def detect_pipes_and_text(self, image_path: str) -> Dict[str, Any]:
        prompt = """/no_think
Analyze this P&ID (Piping and Instrumentation Diagram) drawing. Focus on:

1. PIPE RUNS: Identify each distinct pipe run (continuous line). For each pipe:
   - "tag": the pipe tag text if visible (format like "MR-033022-500-D5EL-CI")
   - "line_type": "primary" (thick solid) or "secondary" (thinner)
   - "approximate_path": list of [x, y] waypoints normalised 0-1000 tracing the pipe route
   - "connections": what the pipe connects to (equipment names, other pipes, OPCs)

2. PIPE TAG LABELS: Find ALL pipe identification labels. Each has format:
   FluidCode-SequenceNo-Diameter-MaterialClass[-InsulationPurpose]
   e.g. "MR-033022-500-D5EL-CI" or "MD-033008A-50-A5E"
   For each tag return:
   - "text": the full tag string
   - "position": [x, y] normalised 0-1000
   - "parsed": {"OperFluidCode":"MR", "TagSequenceNo":"033022", "NominalDiameter":"500", "PipingMaterialsClass":"D5EL", "InsulPurpose":"CI"}

3. OFF-PAGE CONNECTORS (OPC): Arrow symbols at drawing edges with reference labels.
   - "label": the reference text (drawing number like "22125-03300-B-102")
   - "position": [x, y] normalised 0-1000
   - "direction": "Left" or "Right" (which side of drawing)

4. EQUIPMENT: Any equipment shown (heat exchangers, vessels, columns, pumps).
   - "tag": equipment tag (e.g. "E033008", "C033001")
   - "name": equipment type
   - "bbox": [ymin, xmin, ymax, xmax] normalised 0-1000
   - "nozzles": list of nozzle labels if visible (e.g. "-A", "-B", "-C", "-D")

Return a JSON object with keys: "pipes", "pipe_tags", "opcs", "equipment".
No markdown fences, no trailing commas. Valid JSON only.

IMPORTANT: Do not return markdown code fences or comments. Only return the JSON array AND ensure it is valid JSON with commas between objects.
"""
        print("  Calling VLM for pipe/text/OPC detection...")
        default = {"pipes": [], "pipe_tags": [], "opcs": [], "equipment": []}
        data = self._call_vlm_json(prompt, image_path, max_tokens=4096, fallback=default)
        if isinstance(data, list):
            data = {"pipes": data, "pipe_tags": [], "opcs": [], "equipment": []}
        for key in ("pipes", "pipe_tags", "opcs", "equipment"):
            if key not in data:
                data[key] = []
        print(
            f"  VLM returned {len(data['pipes'])} pipes, "
            f"{len(data['pipe_tags'])} tags, "
            f"{len(data['opcs'])} OPCs, "
            f"{len(data['equipment'])} equipment."
        )
        return data
