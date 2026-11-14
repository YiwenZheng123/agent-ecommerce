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

Write-Host "=== 3) Postage question (keyword miss in ch02; answered from the ch03 knowledge base now) ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_postage.json"
Write-Host ""

Write-Host "=== 4) Structured extraction (JSON) ==="
curl.exe -s -X POST "$base/api/extract" -H "Content-Type: application/json" --data-binary "@scripts/payloads/extract.json"
Write-Host ""

# ---------------------------------------------------------------------------------------------
# Chapter 3: knowledge base (needs make db-up, `make kb-build` + `make kb-vectorize` once, BGE-M3 on GPU)
# ---------------------------------------------------------------------------------------------
Write-Host "=== ch03-1) Chinese postage question: expect query_faq (English keyword) and 4.99 USD / free over 50 USD ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_postage_zh.json"
Write-Host ""

Write-Host "=== ch03-2) 'How much is postage?' again: the retrieval-backed query_faq now answers it ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_postage.json"
Write-Host ""

Write-Host "=== ch03-3) /api/kb/search 'postage': the delivery-charges chunk should be top-1 ==="
curl.exe -s -X POST "$base/api/kb/search" -H "Content-Type: application/json" --data-binary "@scripts/payloads/kb_search_postage.json"
Write-Host ""

Write-Host "=== ch03-4) /api/kb/status: expect pending 0 and consistent true ==="
curl.exe -s "$base/api/kb/status"
Write-Host ""
