@echo off
echo ========= Step 1: Set PYTHONPATH =========
set PYTHONPATH=src

echo ========= Step 2: Install missing packages (if needed) =========
pip install rank_bm25 PyMuPDF langchain_community >nul 2>&1

echo ========= Step 3: Run Pytest =========
python -m pytest tests/ -v

echo ========= Step 4: Done =========
pause
