@echo off
echo Starting Intent-Based Semantic Search Engine...
echo.

cd /d C:\Users\BITTU\intent-semantic-search
call venv\Scripts\activate

python api/app.py

echo.
echo Server stopped.
pause