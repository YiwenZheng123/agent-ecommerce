# Chapter 5 demo: LangGraph workflow acceptance calls against a locally running server
# (make db-up, KB vectorized, then uv run uvicorn app.main:app --port 8000).
# Run from the repo root: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch05.ps1
# Also called at the end of scripts/demo.ps1.
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$base = "http://127.0.0.1:8000"

function Invoke-ChatStream([string]$payload) {
    $sse = (curl.exe -s -N -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@scripts/payloads/$payload") -join "`n"
    Write-Host $sse
    $answer = -join ([regex]::Matches($sse, '(?m)^data: (\{"delta".*\})$') | ForEach-Object { ($_.Groups[1].Value | ConvertFrom-Json).delta })
    Write-Host "--- answer text: $answer"
    return $sse
}

function Get-TicketCount {
    (docker compose exec -T -e MYSQL_PWD=cs mysql mysql -ucs customer_service -N -e "SELECT COUNT(*) FROM tickets").Trim()
}

Write-Host "=== ch05-1) Policy question 'Can I return an opened item?': expect a knowledge answer; server log shows node=retrieve ==="
$null = Invoke-ChatStream "ch05_policy.json"
Write-Host ""

Write-Host "=== ch05-2) 'order 1001 logistics' (Chinese): expect the agent to call query_logistics itself (tool event) and answer ==="
$null = Invoke-ChatStream "ch05_logistics.json"
Write-Host ""

Write-Host "=== ch05-3) Complaint (Chinese 'I want to complain'): expect the fixed complaint reply and an options event [human, ticket]; no ticket yet ==="
$before = Get-TicketCount
Write-Host "--- tickets before: $before"
$sse = Invoke-ChatStream "ch05_complaint.json"
$after = Get-TicketCount
Write-Host "--- tickets after the complaint turn: $after (expect unchanged)"
$idMatch = [regex]::Match($sse, '"conversation_id":\s*(\d+)')
if (-not $idMatch.Success) { throw "no conversation_id in the complaint stream" }
$conversationId = $idMatch.Groups[1].Value
Write-Host "--- user clicks 'ticket': POST /api/conversations/$conversationId/tickets"
curl.exe -s -w "`nHTTP %{http_code}`n" -X POST "$base/api/conversations/$conversationId/tickets" -H "Content-Type: application/json" --data-binary "@scripts/payloads/ch05_ticket.json"
$final = Get-TicketCount
Write-Host "--- tickets after the ticket call: $final (expect +1)"
Write-Host ""

Write-Host "=== ch05-4) Chitchat 'Hi there!': expect the fixed greeting, no tool events; server log agent_steps=0 ==="
$null = Invoke-ChatStream "ch05_chitchat.json"
Write-Host ""

Write-Host "=== ch05-5) Phone number only, 'where is the parcel of my order?': expect query_order then query_logistics; server log agent_steps>=3 ==="
$null = Invoke-ChatStream "ch05_multistep.json"
Write-Host ""

Write-Host "Check the server log for the node=retrieve line and the 'turn ...' lines (agent_steps, tools)."
