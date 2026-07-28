import pathlib
import sys

# Ensure backend/ is importable so `import benchmark`, `import model`, `import llm`
# resolve regardless of how pytest is invoked.
BACKEND_DIR = pathlib.Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
