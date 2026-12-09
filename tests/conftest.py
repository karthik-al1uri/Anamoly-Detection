import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Keep tests offline and independent of any local .env: these are set before the
# app's config module runs load_dotenv(override=False).
os.environ.update({
    "MONGO_URL": "mongodb://127.0.0.1:1",
    "MONGO_SERVER_SELECTION_TIMEOUT_MS": "50",
    "OPENAI_API_KEY": "",
    "DATABRICKS_HOST": "",
    "DATABRICKS_TOKEN": "",
    "DATABRICKS_WAREHOUSE_ID": "",
})

for path in (ROOT, ROOT / "apps" / "api"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
