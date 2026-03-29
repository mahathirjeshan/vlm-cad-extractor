
import os
import sys
import unittest
import unittest.mock
from typing import List, Dict, Any

# Add parent directory to path to import pipeline
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import io, render, ai, legend, matching, topology, output
import create_dummy_dxf

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.dxf_path = "test_dummy.dxf"
        create_dummy_dxf.create_dxf(self.dxf_path)
        self.image_path = "test_dummy.png"

    def tearDown(self):
        if os.path.exists(self.dxf_path):
            os.remove(self.dxf_path)
        # image might not be created if mocked, but just in case
        if os.path.exists(self.image_path):
            os.remove(self.image_path)

    def test_pipeline_flow(self):
        print("\nTesting pipeline flow...")

        # 1. Load DXF
        print(f"Loading {self.dxf_path}...")
        doc = io.load_dxf(self.dxf_path)
        self.assertIsNotNone(doc)

        # 2. Extract Primitives
        print("Extracting primitives...")
        primitives = io.extract_primitives(doc)
        self.assertTrue(len(primitives) > 0)
        print(f"Extracted {len(primitives)} primitives.")

        # 3. Get Extents
        extents = io.get_drawing_extents(primitives)
        print(f"Extents: {extents}")

        # 4. Mock render
        with unittest.mock.patch('pipeline.render.dxf_to_image', return_value=self.image_path):
            print("Rendered (mocked) image.")

        # 5. Mock VLM Client
        print("Mocking VLM Client...")

        class MockVLMClient:
            def analyze_legend_image(self, image_path: str) -> List[Dict[str, Any]]:
                return [
                    {
                        "name": "Gate Valve",
                        "sym_path": "Piping\\Valves\\2 Way Common\\Gate Valve.sym",
                        "category": "valve",
                        "bbox": [100, 100, 200, 200], # dummy
                        "geometric_description": "bow tie"
                    }
                ]

            def detect_symbols(self, image_path: str, legend_features: Dict[str, Any]) -> List[Dict[str, Any]]:
                return [
                    {
                        "name": "Gate Valve",
                        "category": "valve",
                        "bbox": [500, 400, 600, 500], # ~middle
                        "confidence": 0.9,
                        "direction": "Horizontal"
                    }
                ]

            def detect_pipes_and_text(self, image_path: str) -> Dict[str, Any]:
                return {
                    "pipes": [],
                    "pipe_tags": [],
                    "opcs": [],
                    "equipment": []
                }

        with unittest.mock.patch('pipeline.ai.VLMClient', side_effect=MockVLMClient):

            # 6. Analyze Legend
            print("Analyzing Legend (mocked)...")
            legend_features = legend.analyze_legend(self.image_path, primitives, extents)
            self.assertIn('Gate Valve', legend_features)
            print(f"Legend features: {list(legend_features.keys())}")

            # 7. Detect Symbols
            print("Detecting Symbols (mocked)...")
            vlm_client = ai.VLMClient()
            symbol_detections = vlm_client.detect_symbols(self.image_path, legend_features)
            self.assertEqual(len(symbol_detections), 1)
            print(f"Symbol detections: {len(symbol_detections)}")

            # 8. Matching
            print("Matching entities...")
            entities = matching.extract_entities_from_detections(symbol_detections, primitives, extents)
            self.assertEqual(len(entities), 1)
            print(f"Matched {len(entities)} entities.")

            # 9. Topology (Trace Pipes)
            print("Tracing pipes...")
            pipe_runs = topology.trace_pipe_runs(primitives)
            self.assertTrue(len(pipe_runs) > 0)
            print(f"Traced {len(pipe_runs)} pipe runs.")

            # 10. Assemble Output
            print("Assembling Output...")
            output_data = output.assemble_output(
                pipes=[],
                pipe_components=[],
                equipment=[],
                nozzles=[],
                instruments=[],
                signals=[],
                opcs=[],
                itemnotes=[],
                labels=[],
                unused_texts=[],
                metadata={}
            )
            self.assertIn("pipe", output_data)
            print("Output assembly successful.")

if __name__ == "__main__":
    unittest.main()
