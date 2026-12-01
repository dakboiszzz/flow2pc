"""New framework CLI; legacy training and evaluation entry points remain intact."""

import sys
from pathlib import Path

# Support the documented repository entry point without requiring an editable
# installation. Resolve relative to this file, not the caller's working dir.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flow2pc.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
