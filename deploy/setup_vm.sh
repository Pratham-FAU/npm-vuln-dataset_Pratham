#!/usr/bin/env bash
# One-time setup of the prediction service on a fresh Ubuntu VM.
# Run on the VM:   curl -fsSL https://raw.githubusercontent.com/Pratham-FAU/npm-vuln-dataset_Pratham/main/deploy/setup_vm.sh | bash
# Re-running it updates the service to the latest version on GitHub.
set -euo pipefail

REPO_URL="https://github.com/Pratham-FAU/npm-vuln-dataset_Pratham.git"
APP_DIR="$HOME/npm-vuln-dataset"

echo "==> Installing Docker and git"
sudo apt-get update -y
sudo apt-get install -y docker.io git
sudo systemctl enable --now docker

echo "==> Getting the latest code"
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$APP_DIR"
fi

echo "==> Building and (re)starting the service on port 8000"
cd "$APP_DIR"
sudo docker build -t ml-prediction-api .
sudo docker rm -f ml-api 2>/dev/null || true
sudo docker run -d --name ml-api --restart unless-stopped -p 8000:8000 ml-prediction-api

if command -v ufw >/dev/null && sudo ufw status | grep -q "Status: active"; then
  sudo ufw allow 8000/tcp
fi

sleep 5
echo "==> Health check:"
curl -fsS http://localhost:8000/health && echo
echo "Done. The service restarts automatically after a reboot."
