# Demo: 4 calls against a locally running server (make db-up, then uv run uvicorn app.main:app --port 8000).
# Run from the repo root: powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
$ErrorActionPreference = "Stop"
$base = "http://127.0.0.1:8000"

Write-Host "=== 1) Logistics lookup: expect a query_logistics tool frame (order 1001 is in transit) ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_logistics.json"
Write-Host ""

Write-Host "=== 2) Policy question: expect a query_faq tool frame that hits ('return') ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_faq.json"
Write-Host ""

Write-Host "=== 3) Postage question: FAQ keyword miss (known limitation, motivates ch03 retrieval) ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_postage.json"
Write-Host ""

Write-Host "=== 4) Structured extraction (JSON) ==="
curl.exe -s -X POST "$base/api/extract" -H "Content-Type: application/json" --data-binary "@scripts/payloads/extract.json"
Write-Host ""
