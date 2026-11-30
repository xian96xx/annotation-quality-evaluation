"""v7 SAM 2.1 boundary snapping: the VLM chooses the instance (a box), SAM draws the pixel boundary."""

import sys
from pathlib import Path

V7_ROOT = Path(__file__).resolve().parent.parent
V5_ROOT = V7_ROOT.parent / "v5_prod_pipeline"
if str(V5_ROOT) not in sys.path:  # reuse v5 geometry / image loading (pure Python + Pillow)
    sys.path.insert(0, str(V5_ROOT))
