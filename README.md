# Cold Start Streaming Defect Detector

[![CI](https://github.com/karthik-al1uri/Anamoly-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/karthik-al1uri/Anamoly-Detection/actions/workflows/ci.yml)
 
 An end-to-end anomaly detection platform for manufacturing quality monitoring during cold-start production, where labeled defect samples are limited or unavailable.
 
 The project combines an unsupervised **PyTorch autoencoder** for anomaly detection with a **FastAPI** backend, **Next.js** dashboard, **OpenAI-powered diagnostics**, **FAISS retrieval**, **MongoDB persistence**, and **Databricks SQL** for scalable event sourcing.
 
 ## Highlights
 
 - **Unsupervised defect detection** using reconstruction error
 - **Local streaming simulation** for real-time anomaly scoring
 - **FastAPI services** for anomalies, diagnostics, health, and ticket previews
 - **Next.js dashboard** for live anomaly monitoring
 - **OpenAI diagnostics** with local fallback behavior
 - **FAISS-backed retrieval** with keyword fallback
 - **MongoDB persistence** for anomalies, diagnostics, and tickets
 - **Databricks SQL integration** with automatic fallback to MongoDB and local JSONL events
 
## Results

MVTec AD `bottle` test set: 83 images, 63 of them defective, all scored by the same trained autoencoder. Numbers come from `python -m ml.evaluation.calibrate_scoring --category bottle`, and the full per-image output is in [`docs/results/bottle_scoring.json`](docs/results/bottle_scoring.json).

| Scoring | Image ROC AUC | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mean reconstruction MSE (original) | 0.502 | 0.422 | 0.941 | 0.254 | 0.400 |
| Per-pixel normalised error, top 1% (`ml/inference/pixel_stats.py`) | **0.982** | **0.952** | **0.984** | **0.952** | **0.968** |

Averaging squared error over the whole image hid small defects. With mean MSE, the model ranked defective and good bottles at random (AUC 0.50). The new score expresses each pixel's error in standard deviations of that pixel's error on defect-free training images, applies a Gaussian blur (σ = 4), and averages the highest 1% of pixels. The model weights are unchanged. The operating threshold is the 99th percentile of training-image scores, so test labels are never used to pick it. (The original row's threshold was tuned on the test set, which flatters it.) Changing the blur to σ ∈ {2, 8} or the top fraction to {0.5%, 5%} keeps AUC between 0.980 and 0.986. The normalised map also localises defects, with a pixel-level ROC AUC of 0.670 against the ground-truth masks. That map is a coarse heat map, not a segmentation.

 ## Architecture
 
 ![System Architecture](docs/Architecture-Diagram.png)
 
 Core runtime flow:
 
 1. A PyTorch autoencoder is trained on normal product imagery.
 2. Incoming frames are scored using reconstruction error.
 3. Frames above the threshold are marked as anomalies.
 4. Events are written locally as JSONL and can also be sourced from Databricks.
 5. The API retrieves recent events using this priority order:
    - Databricks SQL
    - MongoDB
    - local JSONL file
 6. Diagnostic generation enriches anomaly events with retrieval context and LLM analysis.
 7. MongoDB optionally stores anomalies, diagnostic reports, and ticket drafts.
 8. The dashboard renders the latest anomalies, diagnostics, and ticket previews.
 
 Supporting docs:
 
 - `docs/Architecture-Diagram.png`
 - `docs/architecture.js`
 - `docs/architecture.md`
 
 ## Repository Structure
 
 ```text
 .
 ├── apps/
 │   ├── api/                       # FastAPI backend
 │   └── dashboard/                 # Next.js dashboard
 ├── artifacts/                     # Generated models, streams, and retrieval indexes
 ├── data/                          # Local datasets and processed assets
 ├── docs/                          # Architecture assets
 ├── ml/                            # Autoencoder training and inference
 ├── orchestration/                 # Diagnostic, RAG, and ticket-generation logic
 ├── streaming/                     # Local simulator and Databricks-related streaming assets
 ├── .env.example                   # Environment template
 ├── docker-compose.yml             # Local MongoDB runtime
 └── README.md
 ```
 
 ## Tech Stack
 
 - **PyTorch**
 - **Torchvision**
 - **FastAPI**
 - **Next.js 15**
 - **OpenAI API**
 - **FAISS**
 - **MongoDB**
 - **Databricks SQL**
 - **MVTec AD dataset**
 
 ## Prerequisites
 
 Recommended versions:
 
 - **Python 3.13**
 - **Node.js 20+**
 - **npm 10+**
 - **Docker** for local MongoDB
 
 Note: the API dependencies are best installed on **Python 3.13**, because some native packages have compatibility issues on Python 3.14.
 
 ## Quick Start
 
 ### 1. Clone the repository
 
 ```bash
 git clone https://github.com/karthik-al1uri/Anamoly-Detection.git
 cd Anamoly-Detection
 ```
 
 ### 2. Create a Python virtual environment for the API and ML services
 
 ```bash
 python3.13 -m venv .venv-api
 source .venv-api/bin/activate
 ```
 
 ### 3. Install Python dependencies
 
 Base backend and model dependencies:
 
 ```bash
 pip install -r ml/requirements.txt
 pip install -r apps/api/requirements.txt
 ```
 
 Optional integrations for Databricks SQL and FAISS:
 
 ```bash
 pip install -r apps/api/requirements.integrations.txt
 ```
 
 ### 4. Install dashboard dependencies
 
 ```bash
 npm install --prefix apps/dashboard
 ```
 
 ### 5. Create the environment file
 
 ```bash
 cp .env.example .env
 ```
 
 ### 6. Start MongoDB locally
 
 Using Docker Compose:
 
 ```bash
 docker compose up -d mongo
 ```
 
 ### 7. Start the full local app
 
 ```bash
 npm run dev
 ```
 
 Dashboard URL:
 
 ```text
 http://localhost:3000
 ```
 
 API base URL:
 
 ```text
 http://localhost:8000
 ```
 
 ## Environment Variables
 
 The application reads `.env` automatically.
 
 Core variables:
 
 ```env
 APP_NAME=Cold Start Detector API
 API_HOST=0.0.0.0
 API_PORT=8000
 CORS_ORIGINS=http://localhost:3000
 
 MONGO_URL=mongodb://localhost:27017
 MONGO_DB=cold_start_detector
 MONGO_SERVER_SELECTION_TIMEOUT_MS=1000
 
 DASHBOARD_API_BASE_URL=http://localhost:8000
 
 DATABRICKS_HOST=
 DATABRICKS_TOKEN=
 DATABRICKS_WAREHOUSE_ID=
 DELTA_TABLE_NAME=anomaly_events
 
 ANOMALY_EVENTS_PATH=artifacts/stream/anomaly_events.jsonl
 
 OPENAI_API_KEY=
 OPENAI_MODEL=gpt-4o-mini
 
 RETRIEVAL_BACKEND=auto
 FAISS_INDEX_PATH=artifacts/faiss/sop.index
 FAISS_METADATA_PATH=artifacts/faiss/sop.metadata.json
 
 MVTEC_DATASET_PATH=
 ```
 
 ### Minimum local setup
 
 For a working local environment, these are enough:
 
 - `ANOMALY_EVENTS_PATH`
 - `OPENAI_API_KEY`
 - `DASHBOARD_API_BASE_URL`
 - `CORS_ORIGINS`
 
 ### Optional integrations
 
 - **MongoDB**
   - enable persistence for anomalies, diagnostics, and ticket drafts
 - **FAISS**
   - enable vector-style retrieval with fallback to keyword retrieval
 - **Databricks SQL**
   - enable recent anomaly loading from a remote warehouse table
 
 ## Installation by Component
 
 ### API backend
 
 ```bash
 source .venv-api/bin/activate
 pip install -r apps/api/requirements.txt
 ```
 
 ### Optional API integrations
 
 ```bash
 source .venv-api/bin/activate
 pip install -r apps/api/requirements.integrations.txt
 ```
 
 ### Dashboard
 
 ```bash
 npm install --prefix apps/dashboard
 ```
 
 ### ML and streaming
 
 ```bash
 source .venv-api/bin/activate
 pip install -r ml/requirements.txt
 ```
 
 ## Dataset Setup
 
 Place the MVTec AD dataset under:
 
 ```text
 data/raw/mvtec_ad/
 ```
 
 Example layout:
 
 ```text
 data/raw/mvtec_ad/bottle/
   train/good/
   test/good/
   test/broken_large/
   test/broken_small/
   ground_truth/
 ```
 
 Everything inside `data/raw/` is ignored by Git.
 
 ## Local Model Workflow
 
 ### Train the autoencoder
 
 ```bash
 python -m ml.training.train_autoencoder --category bottle
 ```
 
 Training now fits the per-pixel error statistics, sets the threshold from training images, and logs image ROC AUC for both scoring methods.

 ### Upgrade an existing checkpoint (no retraining)

 ```bash
 python -m ml.evaluation.calibrate_scoring --category bottle
 ```

 This fits the per-pixel error statistics, writes them and the new threshold into the checkpoint, and saves `artifacts/evaluation/bottle_scoring.json`. The streaming simulator and the Databricks job use the calibrated score automatically when the checkpoint has these statistics, and fall back to mean MSE when it doesn't.

 ### Run local streaming inference
 
 ```bash
 python -m streaming.simulator.local_stream_inference \
   --dataset-path data/raw/mvtec_ad/bottle/test \
   --checkpoint-path artifacts/models/bottle_autoencoder.pt \
   --fps 5
 ```
 
 This writes anomaly events to:
 
 ```text
 artifacts/stream/anomaly_events.jsonl
 ```
 
 ## Databricks Setup
 
 To enable Databricks SQL as the event source, configure:
 
 ```env
 DATABRICKS_HOST=https://<your-workspace-host>
 DATABRICKS_TOKEN=<your-personal-access-token>
 DATABRICKS_WAREHOUSE_ID=<your-sql-warehouse-id>
 DELTA_TABLE_NAME=<catalog.schema.table-or-schema.table>
 ```
 
 Example:
 
 ```env
 DELTA_TABLE_NAME=default.phase2_anomalies_batch
 ```
 
 The table should expose at least these fields:
 
 - `event_ts`
 - `image_path`
 - `source_label`
 - `mse_score`
 - `threshold`
 - `is_anomaly`
 - `status`
 
 If `category` or `threshold_strategy` are not present, the API supplies safe derived values.
 
 ## MongoDB Setup
 
 The repository includes a local MongoDB runtime:
 
 ```bash
 docker compose up -d mongo
 ```
 
 MongoDB is optional. If it is unavailable, the API continues to work and skips persistence.
 
 ## FAISS Retrieval Setup
 
 Install the optional integrations:
 
 ```bash
 pip install -r apps/api/requirements.integrations.txt
 ```
 
 Then set:
 
 ```env
 RETRIEVAL_BACKEND=faiss
 FAISS_INDEX_PATH=artifacts/faiss/sop.index
 FAISS_METADATA_PATH=artifacts/faiss/sop.metadata.json
 ```
 
 If FAISS is not available, use:
 
 ```env
 RETRIEVAL_BACKEND=auto
 ```
 
 and the system will fall back to keyword retrieval.
 
 ## API Endpoints
 
 Base prefix:
 
 ```text
 /api
 ```
 
 Available routes:
 
 - `GET /api/health`
 - `GET /api/anomalies/recent`
 - `POST /api/diagnostics/from-anomaly`
 - `POST /api/tickets/preview`
 - `POST /api/tickets/from-anomaly`
 
 ### Example health check
 
 ```bash
 curl http://localhost:8000/api/health
 ```
 
 ### Example diagnostics request
 
 ```bash
 curl -X POST http://localhost:8000/api/diagnostics/from-anomaly \
   -H "Content-Type: application/json" \
   -d '{
     "image_path": "demo.png",
     "source_label": "contamination",
     "mse_score": 0.004,
     "threshold": 0.003,
     "status": "anomaly",
     "is_anomaly": true,
     "event_ts": "2026-03-22T00:00:00+00:00",
     "category": "bottle",
     "threshold_strategy": "manual"
   }'
 ```
 
 ## Validation Commands
 
 ### Validate Databricks fetch
 
 ```bash
 PYTHONPATH=apps/api:. .venv-api/bin/python -c "from app.services.databricks import fetch_recent_anomalies; print(fetch_recent_anomalies(5))"
 ```
 
 ### Validate MongoDB connectivity
 
 ```bash
 PYTHONPATH=apps/api:. .venv-api/bin/python -c "from app.services.mongodb import get_database; print(bool(get_database()))"
 ```
 
 ### Validate retrieval
 
 ```bash
 PYTHONPATH=apps/api:. .venv-api/bin/python -c "from orchestration.rag.query_index import query_index; print(query_index('contamination on bottle surface'))"
 ```
 
 ### Validate diagnostics generation
 
 ```bash
 PYTHONPATH=apps/api:. .venv-api/bin/python -c "from app.services.diagnostics import generate_diagnostic_report; payload={'image_path':'demo.png','source_label':'contamination','mse_score':0.004,'threshold':0.003,'status':'anomaly','is_anomaly':True,'event_ts':'2026-03-22T00:00:00+00:00','category':'bottle','threshold_strategy':'databricks_sql'}; report=generate_diagnostic_report(payload); print(report.analysis_source); print(report.ticket_preview.title)"
 ```
 

## Running tests

The test suite runs offline. MongoDB, Databricks and OpenAI are stubbed or disabled, so no `.env` is needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r apps/api/requirements.txt numpy pytest httpx ruff
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # optional: enables the autoencoder tests
pytest -q
ruff check .
```

| File | Covers |
|---|---|
| `tests/test_thresholds.py` | Percentile thresholds, binary metrics, ROC AUC, threshold optimisation and calibration |
| `tests/test_api.py` | FastAPI routes, the local JSONL fallback for recent anomalies, payload validation |
| `tests/test_autoencoder.py` | Autoencoder shape and per-image reconstruction error (skipped without torch) |
| `tests/test_pixel_stats.py` | Error statistics, blur, top-1% scoring; a sub-1% synthetic defect must outscore normal images and be localised |
| `tests/test_priority.py` | Ticket priority from the threshold gap, on both score scales |

CI (`.github/workflows/ci.yml`) runs ruff and pytest on every push and builds the Next.js dashboard.

## License

MIT. See [LICENSE](LICENSE).
