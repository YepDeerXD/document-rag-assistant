"""Launch original application modules from their organized src/ location."""
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "src" / "rag_app"
sys.path.insert(0, str(MODULES))
runpy.run_path(str(MODULES / "desktop_entry.py"), run_name="__main__")
