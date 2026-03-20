# start.py
import subprocess
import sys
import os

print("="*60)
print("Starting Intent-Based Semantic Search Engine")
print("="*60)

# Activate venv and run app
cmd = f"{sys.executable} api/app.py"

try:
    process = subprocess.Popen(cmd, shell=True)
    print(f"Server started with PID: {process.pid}")
    print("\nOpen your browser and go to: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server...")
    process.wait()
except KeyboardInterrupt:
    print("\n\nStopping server...")
    process.terminate()
except Exception as e:
    print(f"Error: {e}")
    input("Press Enter to exit...")