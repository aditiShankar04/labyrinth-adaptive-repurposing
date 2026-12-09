from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PACKAGE_DIR / "results"
BENCHMARK_FILE = PACKAGE_DIR / "benchmark" / "cases.json"

SCENARIOS = {
    "propranolol": DATA_DIR / "propranolol-scenario-v2.json",
    "sildenafil": DATA_DIR / "sildenafil-fgr-scenario.json",
    "xanomeline": DATA_DIR / "xanomeline-pdp-scenario.json",
    "demo": DATA_DIR / "demo-scenario.json",
}
