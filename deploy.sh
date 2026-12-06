#!/usr/bin/env bash
# =====================================================================
# 部署脚本：把论文工程上传到服务器 /data 目录，并同步到 GitHub。
# 用法：bash deploy.sh
# 说明：
#   - 服务器上传需要交互式输入 SSH 密码。
#   - GitHub 同步前需先认证：gh auth login（或配置好 git credential）。
# =====================================================================
set -euo pipefail

SERVER_HOST="219.147.100.43"
SERVER_PORT="6163"
SERVER_USER="user"
SERVER_DIR="/data/nighttime-rs-enhancement"   # /data 下新建的目录
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== [1/2] 上传到服务器 ${SERVER_HOST}:${SERVER_PORT}:${SERVER_DIR} ==="
ssh -p "${SERVER_PORT}" "${SERVER_USER}@${SERVER_HOST}" "mkdir -p '${SERVER_DIR}'"
rsync -avz \
  -e "ssh -p ${SERVER_PORT}" \
  --exclude '.git' \
  --exclude 'data/' \
  --exclude 'checkpoints/' \
  --exclude '*.pt' --exclude '*.pth' --exclude '*.onnx' \
  "${LOCAL_DIR}/" "${SERVER_USER}@${SERVER_HOST}:${SERVER_DIR}/"

echo "=== [2/2] 同步到 GitHub ==="
cd "${LOCAL_DIR}"
git push origin master

echo "=== 完成 ==="
