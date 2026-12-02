import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))

# Must be set before the app is imported.
os.environ.setdefault("PRELOAD_MODEL", "false")
os.environ.setdefault("DB_PATH", str(Path(tempfile.mkdtemp()) / "test_history.db"))
