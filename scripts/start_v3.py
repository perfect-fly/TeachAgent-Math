"""One-click local practice server. No keys, network downloads or model startup."""

import argparse
import json
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.learning.corpus import KG


def ready(url):
    try:
        with build_opener(ProxyHandler({})).open(url + "health", timeout=0.7) as r:
            return json.load(r).get("version") == "teachagent-v3"
    except (OSError, ValueError):
        return False


def main():
    import uvicorn

    args = argparse.ArgumentParser()
    args.add_argument("--port", type=int, default=8033)
    args.add_argument("--no-browser", action="store_true")
    opt = args.parse_args()
    if not (KG / "kg.sqlite").is_file():
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/kg_build_db.py")], check=True, cwd=ROOT)
    url = f"http://127.0.0.1:{opt.port}/"
    if ready(url):
        if not opt.no_browser:
            webbrowser.open(url)
        print("TeachAgent Math v3  " + url)
        return

    def launch():
        for _ in range(60):
            if ready(url):
                webbrowser.open(url)
                return
            time.sleep(0.25)

    print("TeachAgent Math v3  " + url + "\nKeep this window open. Ctrl+C to stop.", flush=True)
    if not opt.no_browser:
        threading.Thread(target=launch, daemon=True).start()
    uvicorn.run(
        "src.api.practice:app", host="127.0.0.1", port=opt.port, proxy_headers=False, access_log=False
    )


if __name__ == "__main__":
    main()
