set -e
PYTHONPATH=apps/api .venv-api/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload &
API_PID=$!
npm run dev --prefix apps/dashboard &
DASHBOARD_PID=$!
cleanup() {
  kill $API_PID $DASHBOARD_PID 2>/dev/null || true
}
trap cleanup EXIT INT TERM
wait
