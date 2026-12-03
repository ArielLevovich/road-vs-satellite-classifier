#!/bin/bash
# Start the classifier UI (port 8050) and keep it running.
#   bash scripts/start_ui.sh
# Safe to run any number of times: does nothing if the UI already answers.
# Packages (cv2, torch) live in .pydeps inside the project, so they survive
# container restarts; only this script has to be run again after a restart.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/.pydeps${PYTHONPATH:+:$PYTHONPATH}"
PORT=${PORT:-8050}

if curl -s -o /dev/null -m 3 "localhost:$PORT/"; then
  echo "UI already running on port $PORT"
  exit 0
fi

cd "$ROOT"
mkdir -p logs
nohup bash -c "
  while true; do
    python -u scripts/ui.py --port $PORT
    echo \"\$(date) UI exited (code \$?), restarting in 5 s\"
    sleep 5
  done" >> logs/ui.log 2>&1 &

for _ in $(seq 60); do
  curl -s -o /dev/null -m 3 "localhost:$PORT/" && break
  sleep 2
done
if curl -s -o /dev/null -m 3 "localhost:$PORT/"; then
  if [ -n "$VSCODE_PROXY_URI" ]; then echo "UI up: ${VSCODE_PROXY_URI//\{\{port\}\}/$PORT}"; else echo "UI up: http://localhost:$PORT"; fi
else
  echo "UI did not start, see logs/ui.log"; exit 1
fi
