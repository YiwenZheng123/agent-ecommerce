# Demo: acceptance calls against a locally running server (make db-up, then uv run uvicorn app.main:app --port 8000).
# Run from the repo root: powershell -ExecutionPolicy Bypass -File scripts/demo.ps1
$ErrorActionPreference = "Stop"
$base = "http://127.0.0.1:8000"

Write-Host "=== 1) Logistics lookup: expect a query_logistics tool frame (order 1001 is in transit) ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_logistics.json"
Write-Host ""

Write-Host "=== 2) Policy question: expect node=retrieve in the server log (query_faq is no longer an agent tool, so no tool frame) and a return-policy answer with [n] citations ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_faq.json"
Write-Host ""

Write-Host "=== 3) Postage question (keyword miss in ch02; ch05: classified product_inquiry, so expect node=retrieve in the server log and the 4.99 USD / free over 50 USD answer with [n] citations) ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_postage.json"
Write-Host ""

Write-Host "=== 4) Structured extraction (JSON) ==="
curl.exe -s -X POST "$base/api/extract" -H "Content-Type: application/json" --data-binary "@scripts/payloads/extract.json"
Write-Host ""

# ---------------------------------------------------------------------------------------------
# Chapter 3: knowledge base (needs make db-up, `make kb-build` + `make kb-vectorize` once, BGE-M3 on GPU)
# ---------------------------------------------------------------------------------------------
Write-Host "=== ch03-1) Chinese postage question: expect node=retrieve in the server log and the 4.99 USD / free over 50 USD answer with [n] citations ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_postage_zh.json"
Write-Host ""

Write-Host "=== ch03-2) 'How much is postage?' again: ch05: the retrieve node answers it (node=retrieve in the server log, [n] citations) ==="
curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_postage.json"
Write-Host ""

Write-Host "=== ch03-3) /api/kb/search 'postage': the delivery-charges chunk should be top-1 ==="
curl.exe -s -X POST "$base/api/kb/search" -H "Content-Type: application/json" --data-binary "@scripts/payloads/kb_search_postage.json"
Write-Host ""

Write-Host "=== ch03-4) /api/kb/status: expect pending 0 and consistent true ==="
curl.exe -s "$base/api/kb/status"
Write-Host ""

# ---------------------------------------------------------------------------------------------
# Chapter 4: hybrid retrieval + rerank, citations, refusal (needs make db-up, the KB rebuilt with the
# ch04 schema (make kb-rebuild), BGE-M3 and bge-reranker-v2-m3 on the GPU)
# ---------------------------------------------------------------------------------------------
Write-Host "=== ch04-1) /api/kb/search, strategy bm25, 'does the k8 keyboard work on mac': top-1 should be a Mechanical Keyboard K8 section ==="
$search = curl.exe -s -X POST "$base/api/kb/search" -H "Content-Type: application/json" --data-binary "@scripts/payloads/kb_search_bm25_k8.json"
$search
$top = ($search | ConvertFrom-Json).items[0]
Write-Host "--- top-1: chunk $($top.chunk_id), $($top.section_path) (bm25 score $($top.scores.bm25))"
Write-Host ""

Write-Host "=== ch04-2) Model-number question: expect [n] markers in the answer and an event: citations frame before done ==="
$sse = (curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_model_number.json") -join "`n"
$sse
$answer = -join ([regex]::Matches($sse, '(?m)^data: (\{"delta".*\})$') | ForEach-Object { ($_.Groups[1].Value | ConvertFrom-Json).delta })
$citationsMatch = [regex]::Match($sse, '(?m)^event: citations\ndata: (.*)$')
Write-Host "--- answer text: $answer"
if (-not $citationsMatch.Success) { throw "no event: citations frame in the stream" }
$citations = ($citationsMatch.Groups[1].Value | ConvertFrom-Json).citations
$marker = [regex]::Match($answer, '\[(\d+)\]')
if (-not $marker.Success) { throw "no [n] marker in the answer" }
$cited = $citations | Where-Object { $_.n -eq [int]$marker.Groups[1].Value } | Select-Object -First 1
Write-Host "--- first marker [$($marker.Groups[1].Value)] -> chunk $($cited.chunk_id) ($($cited.section_path))"
Write-Host ""

Write-Host "=== ch04-3) GET /api/kb/chunks/$($cited.chunk_id): the source text and section path behind that marker ==="
curl.exe -s "$base/api/kb/chunks/$($cited.chunk_id)"
Write-Host ""
Write-Host ""

Write-Host "=== ch04-4) Out-of-KB question 'Do you offer gift wrapping?': expect an explicit refusal and a ticket offer, no [n] ==="
$sse = (curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/chat_out_of_kb.json") -join "`n"
$sse
$answer = -join ([regex]::Matches($sse, '(?m)^data: (\{"delta".*\})$') | ForEach-Object { ($_.Groups[1].Value | ConvertFrom-Json).delta })
Write-Host "--- answer text: $answer"
Write-Host "--- citations event present: $($sse -match '(?m)^event: citations$')"
Write-Host ""

Write-Host "=== ch04-5) Newest low_confidence_questions row: the raw question and its source (entry point) ==="
docker compose exec -T -e MYSQL_PWD=cs mysql mysql -ucs customer_service -e "SELECT * FROM low_confidence_questions ORDER BY id DESC LIMIT 1\G"
Write-Host ""

# ---------------------------------------------------------------------------------------------
# Chapter 5: LangGraph workflow (intent routing, forced retrieval, ReAct agent, scripted replies,
# user-triggered tickets). Also runnable on its own: scripts/demo_ch05.ps1
# ---------------------------------------------------------------------------------------------
& "$PSScriptRoot/demo_ch05.ps1"
