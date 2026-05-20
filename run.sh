#!/bin/bash
# run.sh — Start both backend and frontend

echo "Starting FastAPI backend on http://localhost:8000 ..."
python backend.py &
BACKEND_PID=$!

sleep 2

echo "Starting Streamlit frontend on http://localhost:8501 ..."
streamlit run app.py

# Kill backend when streamlit exits
kill $BACKEND_PID
