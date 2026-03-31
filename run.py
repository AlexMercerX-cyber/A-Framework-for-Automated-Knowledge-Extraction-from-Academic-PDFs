"""
Run script for starting both API server and Streamlit UI.
"""

import subprocess
import sys
import time
import signal
import os


def main():
    processes = []

    # Start FastAPI server
    print("Starting FastAPI server on port 8000...")
    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.server:app",
         "--host", "0.0.0.0", "--port", "8000"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    processes.append(api_proc)

    time.sleep(2)

    # Start Streamlit UI
    print("Starting Streamlit UI on port 8501...")
    ui_proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py",
         "--server.port", "8501", "--server.address", "0.0.0.0",
         "--server.headless", "true"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
    )
    processes.append(ui_proc)

    print("\n" + "=" * 60)
    print("ScholarPipe is running!")
    print("  API:  http://localhost:8000")
    print("  Docs: http://localhost:8000/docs")
    print("  UI:   http://localhost:8501")
    print("=" * 60)
    print("\nPress Ctrl+C to stop all services.\n")

    def cleanup(signum=None, frame=None):
        print("\nShutting down...")
        for p in processes:
            p.terminate()
        for p in processes:
            p.wait(timeout=5)
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    # Wait for any process to exit
    try:
        while True:
            for p in processes:
                if p.poll() is not None:
                    print(f"Process {p.pid} exited with code {p.returncode}")
                    cleanup()
            time.sleep(1)
    except KeyboardInterrupt:
        cleanup()


if __name__ == "__main__":
    main()
