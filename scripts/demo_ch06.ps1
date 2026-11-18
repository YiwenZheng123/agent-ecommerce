# Chapter 6 demo: intent routing, reference resolution and the refund sub-flow against a locally running server
# (make db-up, make db-migrate-ch06, KB vectorized, then start the server with its output teed to a file so the
# per-turn summary log line can be shown here):
#   uv run uvicorn app.main:app --port 8000 2>&1 | Tee-Object .scratch/server.log
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch06.ps1 -ServerLog .scratch/server.log
# Run from the repo root (make demo-ch06 does this). Without -ServerLog the turn lines are skipped.
param([string]$ServerLog = "")
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$base = "http://127.0.0.1:8000"
# Keep in sync with OTHER_REPLY in app/prompts/scripts.py.
$otherReply = "Sorry, I'm not sure I understood that. I can help with orders, shipping, returns and refunds, and product questions. Could you tell me a bit more about what you need?"

# Fail fast when the server is down.
$health = curl.exe -s -o NUL -w "%{http_code}" --max-time 5 "$base/health"
if ($health -ne "200") {
    Write-Host "Server not reachable at $base (GET /health returned '$health'). Run make db-up and make db-migrate-ch06, then start it:"
    Write-Host "  uv run uvicorn app.main:app --port 8000 2>&1 | Tee-Object .scratch/server.log"
    exit 1
}

# Writes a payload (optionally with fields overridden) to a BOM-less temp file and returns its path.
function New-Body([string]$payload, [hashtable]$override = @{}) {
    $obj = Get-Content -Raw -Encoding UTF8 "scripts/payloads/$payload" | ConvertFrom-Json
    foreach ($k in $override.Keys) { $obj | Add-Member -NotePropertyName $k -NotePropertyValue $override[$k] -Force }
    $path = [System.IO.Path]::GetTempFileName()
    [System.IO.File]::WriteAllText($path, ($obj | ConvertTo-Json -Compress), (New-Object System.Text.UTF8Encoding($false)))
    return $path
}

# POSTs a body file to an SSE endpoint, prints the raw stream, returns Events / Answer / ConversationId / Paused.
function Invoke-Sse([string]$url, [string]$bodyFile) {
    $raw = (curl.exe -s -N -X POST "$base$url" -H "Content-Type: application/json" --data-binary "@$bodyFile") -join "`n"
    Remove-Item $bodyFile -ErrorAction SilentlyContinue
    $raw = $raw -replace "`r", ""
    Write-Host $raw
    $events = @()
    foreach ($block in ($raw -split "`n`n")) {
        $name = [regex]::Match($block, '(?m)^event: (\S+)').Groups[1].Value
        $data = [regex]::Match($block, '(?m)^data: (.*)$').Groups[1].Value
        if ($data) { $events += [pscustomobject]@{ Name = $name; Data = ($data | ConvertFrom-Json) } }
    }
    $answer = -join ($events | Where-Object { $_.Data.PSObject.Properties.Name -contains "delta" } | ForEach-Object { $_.Data.delta })
    $done = $events | Where-Object { $_.Name -eq "done" } | Select-Object -Last 1
    $conv = $events | Where-Object { $_.Data.PSObject.Properties.Name -contains "conversation_id" } | Select-Object -First 1
    Write-Host "--- answer text: $answer"
    return @{
        Events = $events
        Answer = $answer
        ConversationId = $(if ($conv) { $conv.Data.conversation_id } else { $null })
        Paused = $(if ($done) { [bool]$done.Data.paused } else { $false })
    }
}

# Prints the last server-log summary line of the conversation; with -AfterResolve only the trace from resolve_reference on.
function Show-TurnLine($conversationId, [switch]$AfterResolve) {
    if (-not $ServerLog -or -not (Test-Path $ServerLog)) {
        Write-Host "--- (no -ServerLog: check the server console for the 'turn conversation=$conversationId' line)"
        return
    }
    Start-Sleep -Milliseconds 500
    $line = Get-Content -Encoding UTF8 $ServerLog | Where-Object { $_ -match "turn conversation=$conversationId " } | Select-Object -Last 1
    if (-not $line) { Write-Host "--- (no turn line for conversation $conversationId in $ServerLog)"; return }
    $trace = [regex]::Match($line, 'trace=(\S+)').Groups[1].Value
    if ($AfterResolve) {
        $i = $trace.IndexOf("resolve_reference")
        if ($i -ge 0) { $trace = $trace.Substring($i) }
    }
    $fields = foreach ($f in "intent", "route", "order_lookup", "queries", "verdict") {
        "$f=" + [regex]::Match($line, "$f=(\S+)").Groups[1].Value
    }
    Write-Host "--- server log: $($fields -join ' ') trace=$trace"
}

Write-Host "=== ch06-1) Odd question: expect the fixed OTHER_REPLY and server log intent=other ==="
$r = Invoke-Sse "/api/chat/stream" (New-Body "ch06_other.json")
Show-TurnLine $r.ConversationId
Write-Host "--- answer equals OTHER_REPLY: $($r.Answer -eq $otherReply)"
Write-Host ""

Write-Host "=== ch06-2) Two turns, one conversation: 'What did I buy in order 1003?' then Chinese 'can this be returned?'; expect after resolve_reference: route=refund_flow, fetch_order, expand_query, retrieve_multi, agent_llm ==="
$r1 = Invoke-Sse "/api/chat/stream" (New-Body "ch06_order_turn1.json")
if ($null -eq $r1.ConversationId) {
    throw "ch06-2 step 1 returned no conversation_id (is the server up and the stream well-formed?); refusing to open a new conversation for turn 2"
}
Show-TurnLine $r1.ConversationId
Write-Host "--- turn 2"
$r2 = Invoke-Sse "/api/chat/stream" (New-Body "ch06_followup.json" @{ conversation_id = $r1.ConversationId })
Show-TurnLine $r2.ConversationId -AfterResolve
Write-Host ""

Write-Host "=== ch06-3) 'I want a refund' with no order number: expect an order_picker event and done.paused=true, then POST /api/chat/resume picking order 1003 ==="
$r3 = Invoke-Sse "/api/chat/stream" (New-Body "ch06_refund_noorder.json")
$picker = $r3.Events | Where-Object { $_.Name -eq "order_picker" } | Select-Object -First 1
Write-Host "--- order_picker event: $([bool]$picker); done.paused: $($r3.Paused)"
$r4 = $null
if (-not $picker -or -not $r3.Paused) {
    Write-Host "--- unexpected: the turn did not pause at the order picker; skipping resume"
} else {
    Write-Host "--- user picks order 1003: POST /api/chat/resume"
    $r4 = Invoke-Sse "/api/chat/resume" (New-Body "ch06_resume.json" @{ conversation_id = $r3.ConversationId })
    Show-TurnLine $r3.ConversationId
}
Write-Host ""

Write-Host "=== ch06-4) Refund ticket (reason=defective): submitted only when the resumed turn offered the refund option ==="
$hasRefund = $false
if ($r4) {
    $opt = $r4.Events | Where-Object { $_.Name -eq "options" } | Select-Object -Last 1
    $hasRefund = [bool]($opt -and ($opt.Data.options -contains "refund"))
}
if ($hasRefund) {
    Write-Host "--- refund option offered: POST /api/conversations/$($r3.ConversationId)/refund-tickets"
    $bodyFile = New-Body "ch06_refund_ticket.json"
    curl.exe -s -w "`nHTTP %{http_code}`n" -X POST "$base/api/conversations/$($r3.ConversationId)/refund-tickets" -H "Content-Type: application/json" --data-binary "@$bodyFile"
    Remove-Item $bodyFile -ErrorAction SilentlyContinue
} else {
    Write-Host "--- the verdict was not eligible (no refund option in the resumed turn): skipping the refund ticket"
}
