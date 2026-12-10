"""v6 precision lab: P2 high-resolution ruler view, GrabCut snapping and bias calibration."""

import sys
from pathlib import Path

V6_ROOT = Path(__file__).resolve().parent.parent
V5_ROOT = V6_ROOT.parent / "v5_prod_pipeline"
if str(V5_ROOT) not in sys.path:  # reuse the v5 production package read-only
    sys.path.insert(0, str(V5_ROOT))
