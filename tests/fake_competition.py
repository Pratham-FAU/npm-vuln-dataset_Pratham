"""Imitates the competition server: serves an input CSV, calls /predict, receives the upload.

Usage: start the service (python main.py), then
    .venv/bin/python tests/fake_competition.py examples/input_express.csv
"""

import http.server
import sys
import threading
import time

import requests

PORT = 8765
received = {}


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = open(sys.argv[1], "rb").read()
        self.send_response(200)
        self.send_header("Content-Type", "text/csv")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        received["body"] = self.rfile.read(int(self.headers["Content-Length"])).decode()
        received["time"] = time.time()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status": "received"}')

    def log_message(self, *args):
        pass


server = http.server.HTTPServer(("127.0.0.1", PORT), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()

base = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
print("health:", requests.get(f"{base}/health", timeout=5).json())
start = time.time()
r = requests.post(f"{base}/predict", timeout=10, json={
    "testdata_download_endpoint": f"http://127.0.0.1:{PORT}/input.csv",
    "prediction_upload_endpoint": f"http://127.0.0.1:{PORT}/upload"})
print("predict:", r.json())
while "body" not in received and time.time() - start < 10:
    time.sleep(0.05)
if "body" not in received:
    sys.exit("FAILED: no prediction uploaded within 10 seconds")
print(f"uploaded after {received['time'] - start:.2f}s")
csv_part = [l for l in received["body"].splitlines() if l.startswith("target_") or l[:1].isdigit()]
print("\n".join(csv_part))
