import hashlib
import re
import os
import base64
import json
import time
import logging
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum
from openai import OpenAI, APIError, APITimeoutError, APIConnectionError, RateLimitError
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configuration constants
MAX_RETRIES = 5
DEFAULT_TIMEOUT = 120  # Increased for large processing
MAX_TOKENS_DEFAULT = 4096
MAX_TOKENS_LARGE = 8192
CACHE_DIR = os.path.join("data", "temp", "vlm_cache")


class APIErrorType(Enum):
    """Enumeration of API error types for specific handling."""
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    RATE_LIMIT = "rate_limit"
    INCOMPLETE_RESPONSE = "incomplete_response"
    INVALID_JSON = "invalid_json"
    UNKNOWN = "unknown"


@dataclass
class APIRetryConfig:
    """Configuration for API retry behavior."""
    max_retries: int = MAX_RETRIES
    base_delay: float = 2.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    timeout: int = DEFAULT_TIMEOUT


class IncompleteJSONError(Exception):
    """Raised when JSON response is incomplete or truncated."""
    pass


class VLMClient:
    """Vision Language Model client with robust error handling, streaming, and retry logic."""

    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.model = os.getenv("AI_MODEL", "qwen/qwen3-vl-32b-instruct")
        self.base_url = "https://openrouter.ai/api/v1"
        self.default_timeout = timeout

        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment variables")

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=timeout,
        )
        os.makedirs(CACHE_DIR, exist_ok=True)
        logger.info(f"VLMClient initialized with model: {self.model}, timeout: {timeout}s")

    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64 string."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _validate_json_response(self, content: str) -> tuple[bool, str, Optional[str]]:
        """
        Validate if JSON response is complete and well-formed.

        Returns:
            tuple: (is_valid, cleaned_content, error_message)
        """
        if not content or not content.strip():
            return False, "", "Empty response received"

        cleaned = self._clean_json(content)

        # Check for unclosed braces/brackets
        open_braces = cleaned.count('{') - cleaned.count('}')
        open_brackets = cleaned.count('[') - cleaned.count(']')

        if open_braces != 0:
            return False, cleaned, f"Unclosed braces: {open_braces} remaining"
        if open_brackets != 0:
            return False, cleaned, f"Unclosed brackets: {open_brackets} remaining"

        # Try to parse
        try:
            json.loads(cleaned)
            return True, cleaned, None
        except json.JSONDecodeError as e:
            # Check for common truncation patterns
            lines = cleaned.split('\n')
            last_line = lines[-1].strip() if lines else ""

            # Detect if it looks like the response was cut off
            if last_line and not last_line.endswith(('}', ']', '"', 'true', 'false', 'null')):
                return False, cleaned, f"JSON appears truncated at line {len(lines)}: {last_line[:50]}..."

            return False, cleaned, f"JSON decode error: {str(e)}"

    def _clean_json(self, content: str) -> str:
        """
        Extract and fix JSON from VLM response.
        Handles common VLM JSON output issues like missing commas and double braces.
        """
        if not content:
            return ""

        # Remove markdown code fences
        content = re.sub(r"```json\s*", "", content, flags=re.IGNORECASE)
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

        if start != -1 and end != -1 and end >= start:
            content = content[start : end + 1]

        # Fix common VLM JSON issues
        # 1. Remove double braces {{ }} (Python format string syntax, not JSON)
        content = content.replace("{{", "{")
        content = content.replace("}}", "}")

        # 2. Fix missing commas between objects in arrays
        content = re.sub(r"\}\s+\{", "}, {", content)

        # 3. Fix trailing commas before closing bracket (e.g., "},]" -> "}]")
        content = re.sub(r",\s*\]", "]", content)

        # 4. Fix trailing commas before closing brace
        content = re.sub(r",\s*\}", "}", content)

        # 5. Fix malformed numeric keys like "0": instead of "geometric_description":
        content = re.sub(
            r'"(\d+)":\s*"(Two|A\s|Three|Four|Diamond|Circle|Triangle|Rectangle|Line|Small|Large|Vertical|Horizontal)',
            r'"geometric_description": "\2',
            content
        )

        # 6. Fix malformed "label": "geometric_description": pattern (legend specific)
        content = re.sub(
            r'"label":\s*"geometric_description":',
            '"geometric_description":',
            content
        )

        # 7. Fix nested bbox objects: "bbox": {"bbox": [...], ...} -> "bbox": [...], ...
        content = re.sub(
            r'"bbox":\s*\{\s*"bbox":\s*(\[[^\]]+\])\s*,\s*"label":\s*"([^"]*)"\s*\}',
            r'"bbox": \1, "label": "\2"',
            content
        )

        # 8. Fix malformed "label": "confidence": pattern (main drawing specific)
        content = re.sub(
            r'"label":\s*"confidence":\s*(0\.\d+|1\.0|1)',
            r'"confidence": \1',
            content
        )

        # 9. Fix incomplete bbox arrays with only 2 values (main drawing specific)
        content = re.sub(
            r'"bbox":\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]\s*,\s*"(label|confidence)"',
            r'"bbox": [\1, \2, \1, \2], "\3"',
            content
        )

        return content.strip()

    def _classify_error(self, error: Exception, raw_content: str = "") -> APIErrorType:
        """Classify an exception into specific error types."""
        if isinstance(error, APITimeoutError):
            return APIErrorType.TIMEOUT
        elif isinstance(error, APIConnectionError):
            return APIErrorType.CONNECTION
        elif isinstance(error, RateLimitError):
            return APIErrorType.RATE_LIMIT
        elif isinstance(error, json.JSONDecodeError) or isinstance(error, IncompleteJSONError):
            return APIErrorType.INVALID_JSON
        elif raw_content and self._looks_incomplete(raw_content):
            return APIErrorType.INCOMPLETE_RESPONSE
        else:
            return APIErrorType.UNKNOWN

    def _looks_incomplete(self, content: str) -> bool:
        """Quick check if response looks incomplete."""
        if not content:
            return True

        open_braces = content.count('{') - content.count('}')
        open_brackets = content.count('[') - content.count(']')

        if open_braces != 0 or open_brackets != 0:
            return True

        # Check for trailing incomplete tokens
        stripped = content.strip()
        if stripped and not stripped.endswith(('}', ']', '"', 'true', 'false', 'null')):
            return True

        return False

    def _calculate_retry_delay(self, attempt: int, config: APIRetryConfig, error_type: APIErrorType) -> float:
        """Calculate retry delay with exponential backoff and jitter."""
        import random

        # Base exponential delay
        delay = min(
            config.base_delay * (config.exponential_base ** attempt),
            config.max_delay
        )

        # Add jitter to prevent thundering herd
        delay = delay * (0.5 + random.random() * 0.5)

        # Rate limits get longer delays
        if error_type == APIErrorType.RATE_LIMIT:
            delay = min(delay * 2, config.max_delay)

        return delay

    def _stream_response(
        self,
        prompt: str,
        image_path: str,
        max_tokens: int = MAX_TOKENS_DEFAULT,
        timeout: Optional[int] = None
    ) -> str:
        """
        Stream response from VLM and accumulate chunks.
        Handles stream interruption gracefully.
        """
        base64_image = self._encode_image(image_path)
        timeout = timeout or self.default_timeout

        accumulated_content = []
        stream_error = None
        chunk_count = 0
        start_time = time.time()

        try:
            logger.info(f"Starting streaming request with max_tokens={max_tokens}, timeout={timeout}s")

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
                timeout=timeout,
                stream=True,  # Enable streaming
            )

            for chunk in response:
                chunk_count += 1
                if chunk.choices and chunk.choices[0].delta.content:
                    content_piece = chunk.choices[0].delta.content
                    accumulated_content.append(content_piece)

                # Log progress every 50 chunks for long responses
                if chunk_count % 50 == 0:
                    elapsed = time.time() - start_time
                    logger.debug(f"Streamed {chunk_count} chunks in {elapsed:.1f}s")

            elapsed = time.time() - start_time
            logger.info(f"Streaming completed: {chunk_count} chunks in {elapsed:.1f}s")

        except Exception as e:
            stream_error = e
            elapsed = time.time() - start_time
            logger.warning(f"Stream interrupted after {chunk_count} chunks ({elapsed:.1f}s): {str(e)}")

        full_content = "".join(accumulated_content)

        # If stream was interrupted but we got some content, try to use it
        if stream_error and full_content:
            if self._looks_incomplete(full_content):
                raise IncompleteJSONError(
                    f"Stream interrupted after {elapsed:.1f}s with incomplete content. "
                    f"Received {len(full_content)} chars, {chunk_count} chunks. "
                    f"Error: {str(stream_error)}"
                )
            # If content looks complete despite error, log warning and return
            logger.warning(f"Stream had error but content appears complete. Error: {str(stream_error)}")

        if stream_error and not full_content:
            raise stream_error

        return full_content

    def _call_api_with_retry(
        self,
        prompt: str,
        image_path: str,
        max_tokens: int = MAX_TOKENS_DEFAULT,
        use_streaming: bool = True,
        config: Optional[APIRetryConfig] = None,
    ) -> str:
        """
        Make API call with robust retry logic and error handling.

        Args:
            prompt: The prompt text
            image_path: Path to the image
            max_tokens: Maximum tokens to generate
            use_streaming: Whether to use streaming (recommended for large responses)
            config: Retry configuration

        Returns:
            Raw response content
        """
        config = config or APIRetryConfig()
        last_error = None
        last_content = ""

        for attempt in range(config.max_retries + 1):
            start_time = time.time()

            try:
                logger.info(f"API call attempt {attempt + 1}/{config.max_retries + 1} "
                          f"(streaming={use_streaming}, max_tokens={max_tokens})")

                if use_streaming:
                    content = self._stream_response(
                        prompt, image_path, max_tokens,
                        timeout=config.timeout
                    )
                else:
                    content = self._call_vlm_sync(prompt, image_path, max_tokens, config.timeout)

                elapsed = time.time() - start_time
                logger.info(f"API call succeeded in {elapsed:.1f}s, received {len(content)} chars")

                # Validate the response is complete
                if self._looks_incomplete(content):
                    raise IncompleteJSONError(f"Response appears incomplete ({len(content)} chars)")

                return content

            except Exception as e:
                elapsed = time.time() - start_time
                error_type = self._classify_error(e, last_content)
                last_error = e

                logger.warning(f"Attempt {attempt + 1} failed after {elapsed:.1f}s: "
                             f"{error_type.value} - {str(e)}")

                if attempt < config.max_retries:
                    delay = self._calculate_retry_delay(attempt, config, error_type)
                    logger.info(f"Retrying in {delay:.1f}s (attempt {attempt + 2}/{config.max_retries + 1})")
                    time.sleep(delay)
                else:
                    logger.error(f"All {config.max_retries + 1} attempts failed. Last error: {str(e)}")
                    break

        # All retries exhausted
        if last_error:
            raise last_error
        raise APIError("All retry attempts failed without specific error")

    def _call_vlm_sync(
        self,
        prompt: str,
        image_path: str,
        max_tokens: int = MAX_TOKENS_DEFAULT,
        timeout: Optional[int] = None
    ) -> str:
        """Synchronous (non-streaming) API call."""
        base64_image = self._encode_image(image_path)
        timeout = timeout or self.default_timeout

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
            timeout=timeout,
        )
        return response.choices[0].message.content

    def _cache_key(self, prompt: str, image_path: str) -> str:
        """Generate cache key for request."""
        h = hashlib.sha256()
        h.update(prompt.encode())
        h.update(os.path.basename(image_path).encode())
        h.update(self.model.encode())
        if os.path.exists(image_path):
            h.update(str(os.path.getmtime(image_path)).encode())
        return h.hexdigest()[:16]

    def _load_cache(self, key: str) -> Any:
        """Load cached response if available."""
        path = os.path.join(CACHE_DIR, f"{key}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                logger.info(f"Using cached VLM response ({key})")
                return json.load(f)
        return None

    def _save_cache(self, key: str, data: Any) -> None:
        """Save response to cache."""
        path = os.path.join(CACHE_DIR, f"{key}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _call_vlm_json(
        self,
        prompt: str,
        image_path: str,
        max_tokens: int = MAX_TOKENS_DEFAULT,
        fallback: Any = None,
        use_streaming: bool = True,
        config: Optional[APIRetryConfig] = None,
    ) -> Any:
        """
        Enhanced VLM JSON call with streaming, retries, and validation.

        Args:
            prompt: The prompt text
            image_path: Path to the image
            max_tokens: Maximum tokens to generate
            fallback: Fallback value if all retries fail
            use_streaming: Whether to use streaming for large responses
            config: Optional retry configuration
        """
        cache_key = self._cache_key(prompt, image_path)
        cached = self._load_cache(cache_key)
        if cached is not None:
            return cached

        raw_content = ""
        config = config or APIRetryConfig()

        try:
            # Make API call with retry logic
            raw_content = self._call_api_with_retry(
                prompt, image_path, max_tokens, use_streaming, config
            )

            # Validate and parse JSON
            is_valid, cleaned, error_msg = self._validate_json_response(raw_content)

            # Save debug output
            debug_path = os.path.join(CACHE_DIR, f"debug_{cache_key}.json")
            with open(debug_path, "w", encoding="utf-8") as f:
                f.write(cleaned)

            if not is_valid:
                logger.error(f"JSON validation failed: {error_msg}")
                logger.error(f"Raw content preview: {raw_content[:500]}...")
                raise IncompleteJSONError(f"Invalid JSON response: {error_msg}")

            # Parse the JSON
            result = json.loads(cleaned)
            self._save_cache(cache_key, result)
            return result

        except IncompleteJSONError:
            # If we got content but it's incomplete, try to use partial data
            if raw_content and fallback is not None:
                partial = self._attempt_partial_recovery(raw_content)
                if partial is not None:
                    logger.warning("Using partial recovery of incomplete response")
                    self._save_cache(cache_key, partial)
                    return partial
            raise

        except Exception as e:
            logger.error(f"API call failed after all retries: {str(e)}")

            # Log partial response for debugging
            if raw_content:
                error_log_path = os.path.join(CACHE_DIR, f"error_{cache_key}.txt")
                with open(error_log_path, "w", encoding="utf-8") as f:
                    f.write(f"Error: {str(e)}\n\nRaw content:\n{raw_content}")
                logger.info(f"Error log saved to {error_log_path}")

            if fallback is not None:
                logger.warning(f"Using fallback value: {fallback}")
                return fallback
            raise

    def _attempt_partial_recovery(self, raw_content: str) -> Optional[Any]:
        """Attempt to recover partial data from incomplete JSON."""
        if not raw_content:
            return None

        cleaned = self._clean_json(raw_content)

        # Try to extract array elements from truncated JSON
        # Pattern: look for complete objects within an array
        array_pattern = re.search(r'\[\s*(\{[^{}]*\}(?:\s*,\s*\{[^{}]*\})*)', cleaned, re.DOTALL)
        if array_pattern:
            try:
                # Try to complete the array
                partial_array = "[" + array_pattern.group(1) + "]"
                return json.loads(partial_array)
            except json.JSONDecodeError:
                pass

        # Try to extract a single object
        object_pattern = re.search(r'(\{[^{}]*\})', cleaned, re.DOTALL)
        if object_pattern:
            try:
                return json.loads(object_pattern.group(1))
            except json.JSONDecodeError:
                pass

        return None

    # ------------------------------------------------------------------
    # Step 2 – Legend analysis
    # ------------------------------------------------------------------

    def analyze_legend_image(
        self,
        image_path: str,
        use_streaming: bool = False,
        timeout: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Analyze legend image to detect symbols.

        Args:
            image_path: Path to the legend image
            use_streaming: Whether to use streaming (typically not needed for legends)
            timeout: Custom timeout for this call
        """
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
        logger.info("Calling VLM for legend analysis...")

        config = APIRetryConfig(timeout=timeout or 60)  # Legends typically faster

        data = self._call_vlm_json(
            prompt, image_path,
            max_tokens=MAX_TOKENS_DEFAULT,
            fallback=[],
            use_streaming=use_streaming,
            config=config
        )

        if isinstance(data, dict):
            data = data.get("symbols", data.get("detections", []))

        logger.info(f"VLM returned {len(data)} legend symbols")
        return data

    # ------------------------------------------------------------------
    # Step 3 – Coarse symbol detection in main drawing
    # ------------------------------------------------------------------

    def detect_symbols(
        self,
        image_path: str,
        legend_features: Dict[str, Any],
        use_streaming: bool = True,
        timeout: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Detect symbols in main drawing based on legend features.

        Args:
            image_path: Path to the main drawing image
            legend_features: Features extracted from legend analysis
            use_streaming: Whether to use streaming (recommended for large drawings)
            timeout: Custom timeout for this call
        """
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
        logger.info("Calling VLM for main drawing symbol detection...")

        config = APIRetryConfig(timeout=timeout or DEFAULT_TIMEOUT)

        data = self._call_vlm_json(
            prompt, image_path,
            max_tokens=MAX_TOKENS_DEFAULT,
            fallback=[],
            use_streaming=use_streaming,
            config=config
        )

        if isinstance(data, dict):
            data = data.get("detections", data.get("symbols", []))

        logger.info(f"VLM returned {len(data)} symbol detections")
        return data

    # ------------------------------------------------------------------
    # Step 3b – Pipe runs, text labels, OPCs, connectivity
    # ------------------------------------------------------------------

    def detect_pipes_and_text(
        self,
        image_path: str,
        use_streaming: bool = True,
        timeout: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Detect pipes, text labels, OPCs, and equipment in drawing.

        Args:
            image_path: Path to the drawing image
            use_streaming: Whether to use streaming (highly recommended for this call)
            timeout: Custom timeout for this call
        """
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
        logger.info("Calling VLM for pipe/text/OPC detection...")

        # This call typically needs more tokens and longer timeout
        config = APIRetryConfig(
            timeout=timeout or 180,  # Longer timeout for complex detection
            max_retries=MAX_RETRIES
        )

        default = {"pipes": [], "pipe_tags": [], "opcs": [], "equipment": []}

        data = self._call_vlm_json(
            prompt, image_path,
            max_tokens=MAX_TOKENS_LARGE,  # Use larger token limit for this complex task
            fallback=default,
            use_streaming=use_streaming,
            config=config
        )

        if isinstance(data, list):
            data = {"pipes": data, "pipe_tags": [], "opcs": [], "equipment": []}

        for key in ("pipes", "pipe_tags", "opcs", "equipment"):
            if key not in data:
                data[key] = []

        logger.info(
            f"VLM returned {len(data['pipes'])} pipes, "
            f"{len(data['pipe_tags'])} tags, "
            f"{len(data['opcs'])} OPCs, "
            f"{len(data['equipment'])} equipment"
        )
        return data
