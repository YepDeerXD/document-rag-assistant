"""Create only fictional demo TXT files for offline portfolio verification."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "rag_app"))
from portfolio_demo import create_documents

if __name__ == "__main__":
    output=ROOT/"sample_docs"
    if output.exists():
        raise SystemExit("The demo directory already exists; remove it manually if appropriate.")
    files=create_documents(output)
    print("Created", len(files), "synthetic documents in", output)
