# Demo: 3 calls against a locally running server (uv run uvicorn app.main:app --port 8000).
# Run from the repo root: powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
$ErrorActionPreference = "Stop"
$base = "http://127.0.0.1:8000"

Write-Host "=== 1) Chat turn 1 (streaming SSE) ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/turn1.json"
Write-Host ""

Write-Host "=== 2) Chat turn 2 (same session, must remember size 42) ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/turn2.json"
Write-Host ""

Write-Host "=== 3) Structured extraction (JSON) ==="
curl.exe -s -X POST "$base/api/extract" -H "Content-Type: application/json" --data-binary "@scripts/payloads/extract.json"
Write-Host ""
