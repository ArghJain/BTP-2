"""
Run the Streamlit frontend (Python 3.11.2).
Execute from project root: python run_frontend.py
"""

import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "frontend/app.py", "--server.port=8501"],
        cwd=str(ROOT),
    )
