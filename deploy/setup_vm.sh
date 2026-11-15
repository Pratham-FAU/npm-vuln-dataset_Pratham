#!/usr/bin/env bash
# One-time setup of the prediction service on a fresh Ubuntu VM (runs without Docker,
# because the RRZE VM's 2.4 GB disk is too small for the Docker image).
# Run on the VM:   curl -fsSL https://raw.githubusercontent.com/Pratham-FAU/npm-vuln-dataset_Pratham/main/deploy/setup_vm.sh | bash
# Re-running it updates the service to the latest version on GitHub.
set -euo pipefail

REPO_URL="https://github.com/Pratham-FAU/npm-vuln-dataset_Pratham.git"
APP_DIR="$HOME/npm-vuln-dataset"

echo "==> Installing Python venv support and git"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv git libgomp1

echo "==> Getting the latest code"
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" pull --ff-only
else
  git clone --depth 1 "$REPO_URL" "$APP_DIR"
fi

echo "==> Installing Python packages"
cd "$APP_DIR"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --no-cache-dir -q --upgrade pip
.venv/bin/pip install --no-cache-dir -q -r requirements.txt

echo "==> Installing the system service (starts on boot, restarts on failure)"
sudo tee /etc/systemd/system/pcom-api.service >/dev/null <<UNIT
[Unit]
Description=PCOM npm vulnerability prediction API
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
UNIT
sudo systemctl daemon-reload
sudo systemctl enable pcom-api >/dev/null 2>&1
sudo systemctl restart pcom-api

if command -v ufw >/dev/null && sudo ufw status | grep -q "Status: active"; then
  sudo ufw allow 8000/tcp
fi

sleep 8
echo "==> Health check:"
curl -fsS http://localhost:8000/health && echo
echo "Done. Logs: journalctl -u pcom-api -f"
