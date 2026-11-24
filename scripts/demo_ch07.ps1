# Chapter 7 demo: three-layer conversation context (layer 1 raw, layer 2 rule-truncated, layer 3 async summary).
# Self-contained: the script starts its own server on -Port (default 8017, so a dev server on 8000 is left alone),
# once per segment, each with its own LOG_DIR and checkpoint file under -WorkDir, and stops it afterwards.
# Prerequisites: make db-up, make db-migrate-ch07, make ctx-reset (once), KB vectorized, models on the GPU.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch07.ps1 -OutFile dev-notes/ch07-demo-output.txt
# Run from the repo root (make demo-ch07 does this). Costs API calls (about 60 turns).
#   Segment 1 (default config): 22 turns in one conversation, expect no layer-1 demotion, no summary, no error event.
#   Segment 2 (small demo window): startup budget 5100 / 3570 / 1530; turn 1 states order + request; keep chatting
#     until layer-1 demotion -> summary trigger -> summary done; then the recall question must name the order + request.
#   Segment 3: model_ctx / history_ctx excerpts from the segment 2 log.
# Chinese text lives in scripts/payloads/ch07_turns.json; log patterns use \u escapes so this file stays ASCII.
param(
    [int]$Port = 8017,
    [int]$Segment1Turns = 22,
    [int]$MaxTurns = 40,
    [string]$WorkDir = ".scratch/ch07-demo",
    [string]$OutFile = ""
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$utf8 = New-Object System.Text.UTF8Encoding($false)
$root = (Get-Location).Path
$base = "http://127.0.0.1:$Port"
$turns = Get-Content -Raw -Encoding UTF8 "scripts/payloads/ch07_turns.json" | ConvertFrom-Json
$userId = $turns.user_id

# Log patterns as regex \u escapes so this file stays ASCII (PowerShell 5.1 reads BOM-less files as ANSI).
$reDemote = '\u5c421 \u964d\u7ea7'
$reTrigger = 'summary trigger'
$reDone = 'summary done'
$reTimestamp = '^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} '

if ($OutFile) {
    $OutFile = Join-Path $root $OutFile
    [System.IO.File]::WriteAllText($OutFile, "", $utf8)
}
function Say([string]$text = "") {
    Write-Host $text
    if ($OutFile) { [System.IO.File]::AppendAllText($OutFile, "$text`n", $utf8) }
}

$failures = New-Object System.Collections.Generic.List[string]
function Check([string]$name, [bool]$ok, [string]$detail = "") {
    $tag = if ($ok) { "PASS" } else { "FAIL" }
    Say "[$tag] $name$(if ($detail) { " -- $detail" })"
    if (-not $ok) { $failures.Add($name) }
}

# --- server lifecycle -------------------------------------------------------------------------------------------

function Start-DemoServer([string]$name, [hashtable]$vars) {
    $dir = Join-Path $root (Join-Path $WorkDir $name)
    New-Item -ItemType Directory -Force $dir | Out-Null
    Remove-Item (Join-Path $dir "*") -Force -ErrorAction SilentlyContinue
    $vars = $vars.Clone()
    $vars["LOG_DIR"] = $dir
    $vars["CHECKPOINT_DB_PATH"] = (Join-Path $dir "checkpoints.sqlite")
    $saved = @{}
    foreach ($k in $vars.Keys) {
        $saved[$k] = [Environment]::GetEnvironmentVariable($k)
        [Environment]::SetEnvironmentVariable($k, [string]$vars[$k])
    }
    try {
        $proc = Start-Process -FilePath "uv" -ArgumentList @("run", "uvicorn", "app.main:app", "--port", "$Port") `
            -RedirectStandardOutput (Join-Path $dir "stdout.log") -RedirectStandardError (Join-Path $dir "stderr.log") `
            -WindowStyle Hidden -PassThru
    } finally {
        foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    }
    $deadline = (Get-Date).AddSeconds(240)
    while ((Get-Date) -lt $deadline) {
        $code = curl.exe -s -o NUL -w "%{http_code}" --max-time 3 "$base/health"
        if ($code -eq "200") { return @{ Process = $proc; Dir = $dir; Log = (Join-Path $dir "app.log") } }
        if ($proc.HasExited) { break }
        Start-Sleep -Seconds 2
    }
    Stop-DemoServer @{ Process = $proc }
    throw "server '$name' did not come up on $base (see $dir/stderr.log)"
}

function Stop-DemoServer($server) {
    if ($server -and $server.Process -and -not $server.Process.HasExited) {
        taskkill.exe /PID $server.Process.Id /T /F | Out-Null
    }
}

# --- log helpers --------------------------------------------------------------------------------------------------

# Log records (a record is a timestamped line plus its indented continuation lines).
function Get-Records([string]$log) {
    $records = New-Object System.Collections.Generic.List[string]
    if (-not (Test-Path $log)) { return $records }
    $current = $null
    # The server keeps app.log open for writing: read it with FileShare.ReadWrite.
    $stream = New-Object System.IO.FileStream($log, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    $reader = New-Object System.IO.StreamReader($stream, $utf8)
    try { $text = $reader.ReadToEnd() } finally { $reader.Dispose() }
    foreach ($line in ($text -replace "`r", "" -split "`n")) {
        if ($line -match $reTimestamp) {
            if ($null -ne $current) { $records.Add($current) }
            $current = $line
        } elseif ($null -ne $current) {
            $current += "`n" + $line
        }
    }
    if ($null -ne $current) { $records.Add($current) }
    return $records
}

function Get-Lines([string]$log, [string]$pattern) {
    @(Get-Records $log | Where-Object { ($_ -split "`n")[0] -match $pattern } | ForEach-Object { ($_ -split "`n")[0] })
}

function Get-Time([string]$line) {
    [datetime]::ParseExact($line.Substring(0, 23), "yyyy-MM-dd HH:mm:ss,fff", $null)
}

# --- chat ---------------------------------------------------------------------------------------------------------

# One streamed turn; returns Answer / ConversationId / Errors / Paused / Tools / Seconds.
function Invoke-Turn([string]$message, $conversationId) {
    $body = @{ conversation_id = $conversationId; user_id = $userId; message = $message } | ConvertTo-Json -Compress
    $path = [System.IO.Path]::GetTempFileName()
    [System.IO.File]::WriteAllText($path, $body, $utf8)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $raw = (curl.exe -s -N --max-time 300 -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@$path") -join "`n"
    $sw.Stop()
    Remove-Item $path -ErrorAction SilentlyContinue
    $raw = $raw -replace "`r", ""
    $events = @()
    foreach ($block in ($raw -split "`n`n")) {
        $name = [regex]::Match($block, '(?m)^event: (\S+)').Groups[1].Value
        $data = [regex]::Match($block, '(?m)^data: (.*)$').Groups[1].Value
        if ($data) { $events += [pscustomobject]@{ Name = $name; Data = ($data | ConvertFrom-Json) } }
    }
    $answer = -join ($events | Where-Object { $_.Data.PSObject.Properties.Name -contains "delta" } | ForEach-Object { $_.Data.delta })
    $conv = $events | Where-Object { $_.Data.PSObject.Properties.Name -contains "conversation_id" } | Select-Object -First 1
    $done = $events | Where-Object { $_.Name -eq "done" } | Select-Object -Last 1
    $tools = @($events | Where-Object { $_.Name -eq "tool" -and $_.Data.status -eq "done" } | ForEach-Object { $_.Data.name })
    return @{
        Answer = $answer
        ConversationId = $(if ($conv) { $conv.Data.conversation_id } else { $null })
        Errors = @($events | Where-Object { $_.Name -eq "error" })
        Paused = $(if ($done) { [bool]$done.Data.paused } else { $false })
        Tools = ($tools -join ",")
        Seconds = [math]::Round($sw.Elapsed.TotalSeconds, 1)
    }
}

function Show-Turn([int]$n, [string]$message, $r, [switch]$Full) {
    $answer = $r.Answer -replace "\s+", " "
    if (-not $Full -and $answer.Length -gt 160) { $answer = $answer.Substring(0, 160) + "..." }
    Say ("--- turn {0} ({1}s{2}{3}{4})" -f $n, $r.Seconds, $(if ($r.Tools) { ", tools=$($r.Tools)" }),
        $(if ($r.Paused) { ", paused" }), $(if ($r.Errors.Count) { ", ERROR EVENT" }))
    Say "    user: $message"
    Say "    bot:  $answer"
}

# Prints the cascade lines that appeared since the previous call (by record count).
$script:seen = 0
function Show-NewCascade([string]$log) {
    $lines = Get-Lines $log "$reDemote|summary (trigger|start|done|skip|failed)|budget self-check|ERROR"
    for ($i = $script:seen; $i -lt $lines.Count; $i++) { Say "    log> $($lines[$i])" }
    $script:seen = $lines.Count
}

$server = $null
try {
    # ===========================================================================================================
    Say "=== ch07-0) Migration and checkpoint reset (done before this run) ==="
    Say "make db-migrate-ch07 run twice on the live MySQL (second run clean, the DDL is idempotent); make ctx-reset run once."
    Say "Each segment below starts its own server on port $Port with LOG_DIR and CHECKPOINT_DB_PATH under $WorkDir/<segment>."
    Say ""

    # ===========================================================================================================
    Say "=== ch07-1) Default config: $Segment1Turns turns in one conversation -> no layer-1 demotion, no summary, no error event (acceptance 1, 3) ==="
    $server = Start-DemoServer "seg1-default" @{}
    $log1 = $server.Log
    $script:seen = 0
    Show-NewCascade $log1
    $conv1 = $null
    $errors1 = 0
    $paused1 = 0
    for ($i = 0; $i -lt $Segment1Turns; $i++) {
        $msg = $turns.chat[$i % $turns.chat.Count]
        $r = Invoke-Turn $msg $conv1
        if ($null -eq $conv1) { $conv1 = $r.ConversationId }
        if ($null -eq $conv1) { throw "segment 1 turn 1 returned no conversation_id" }
        $errors1 += $r.Errors.Count
        if ($r.Paused) { $paused1++ }
        Show-Turn ($i + 1) $msg $r
        Show-NewCascade $log1
    }
    Start-Sleep -Seconds 2
    $turnLines1 = Get-Lines $log1 "turn conversation=$conv1 "
    $hist1 = Get-Lines $log1 "history_ctx conversation=$conv1 "
    Say ""
    Say "conversation=$conv1 turn lines=$($turnLines1.Count)"
    Say "last history_ctx header: $($hist1 | Select-Object -Last 1)"
    # A turn paused at the order picker writes no "turn" line until it is resumed, so every completed (non-paused)
    # turn must have exactly one turn line, and at least 20 turns must have completed.
    $completed1 = $Segment1Turns - $paused1
    Check "seg1 every completed turn logged ($completed1 completed + $paused1 paused at the order picker = $Segment1Turns streamed)" ($turnLines1.Count -eq $completed1 -and $completed1 -ge 20) "$($turnLines1.Count) turn lines"
    Check "seg1 no layer-1 demotion" ((Get-Lines $log1 $reDemote).Count -eq 0)
    Check "seg1 no summary trigger" ((Get-Lines $log1 $reTrigger).Count -eq 0)
    Check "seg1 no error event" ($errors1 -eq 0) "$errors1 error events"
    Stop-DemoServer $server
    $server = $null
    Say ""

    # ===========================================================================================================
    Say "=== ch07-2) Demo config restart: budget 5100 / 3570 / 1530, then the cascade, then recall from the summary (acceptance 2, 4) ==="
    $demoVars = [ordered]@{
        MODEL_CONTEXT_WINDOW = "18000"; MAX_OUTPUT_TOKENS = "2000"; MAX_USER_INPUT_TOKENS = "2000"
        MAX_AGENT_STEPS = "3"; TOOL_RESULT_MAX_TOKENS = "1200"; RERANK_TOP_K = "5"
    }
    Say ("config: " + (($demoVars.Keys | ForEach-Object { "$_=$($demoVars[$_])" }) -join " "))
    $vars = @{}
    foreach ($k in $demoVars.Keys) { $vars[$k] = $demoVars[$k] }
    $server = Start-DemoServer "seg2-demo" $vars
    $log2 = $server.Log
    $script:seen = 0
    Show-NewCascade $log2
    $budgetLine = Get-Lines $log2 "budget self-check window=" | Select-Object -Last 1
    Check "seg2 startup budget history=5100 layer1=3570 layer2=1530" ([bool]($budgetLine -match "window=18000 .*history=5100 layer1=3570 layer2=1530")) $budgetLine

    $conv2 = $null
    $n = 0
    $chatIndex = 0
    $doneLine = $null
    while ($n -lt $MaxTurns) {
        if ($n -eq 0) { $msg = $turns.opening } else { $msg = $turns.chat[$chatIndex % $turns.chat.Count]; $chatIndex++ }
        $r = Invoke-Turn $msg $conv2
        $n++
        if ($null -eq $conv2) { $conv2 = $r.ConversationId }
        if ($null -eq $conv2) { throw "segment 2 turn 1 returned no conversation_id" }
        Show-Turn $n $msg $r -Full:($n -eq 1)
        Show-NewCascade $log2
        $doneLine = Get-Lines $log2 "$reDone conversation=$conv2 " | Select-Object -First 1
        if ($doneLine) { break }
        if ((Get-Lines $log2 "$reTrigger .*conversation=$conv2\b").Count -gt 0) {
            # The summary runs in the background; give it time before the next turn (it never blocks a reply).
            $deadline = (Get-Date).AddSeconds(45)
            while (-not $doneLine -and (Get-Date) -lt $deadline) {
                Start-Sleep -Seconds 1
                $doneLine = Get-Lines $log2 "$reDone conversation=$conv2 " | Select-Object -First 1
                if ((Get-Lines $log2 "summary failed conversation=$conv2 ").Count) { break }
            }
            Show-NewCascade $log2
            if ($doneLine) { break }
        }
    }
    Say ""
    Say "turns until the first summary segment: $n"
    $demoteLine = Get-Lines $log2 "$reDemote.*conversation=$conv2\b" | Select-Object -First 1
    $triggerLine = Get-Lines $log2 "$reTrigger .*conversation=$conv2\b" | Select-Object -First 1
    Check "seg2 layer-1 demotion logged" ([bool]$demoteLine) $demoteLine
    Check "seg2 summary trigger logged" ([bool]$triggerLine) $triggerLine
    Check "seg2 summary done (segment 1) logged" ([bool]($doneLine -match "\u7b2c1\u6bb5")) $doneLine
    if ($demoteLine -and $triggerLine) {
        Check "seg2 cascade order: demotion before trigger" ((Get-Time $demoteLine) -le (Get-Time $triggerLine))
    }

    Say ""
    # Acceptance 4 (user decision 2026-11-20): the triggering turn keeps running while the summary runs. The order of
    # "summary done" and the reply does not matter. Rule:
    #   (a) the turn progressed during the summary: at least one app.graph / app.context line of this conversation is
    #       logged strictly between "summary start" and "summary done" (or the turn line itself comes after the start);
    #   (b) the turn was not slowed down by it: its latency_ms is no higher than the slowest turn of this segment that
    #       had no summary running (i.e. it is not an outlier).
    Say "--- acceptance 4: the triggering turn keeps running while the summary runs"
    if ($triggerLine -and $doneLine) {
        $tDone = Get-Time $doneLine
        # The start of the run that produced this done line, and the trigger that scheduled it.
        $startLine = Get-Lines $log2 "summary start conversation=$conv2 " | Where-Object { (Get-Time $_) -le $tDone } | Select-Object -Last 1
        $tStart = Get-Time $startLine
        $trigLine = Get-Lines $log2 "$reTrigger .*conversation=$conv2\b" | Where-Object { (Get-Time $_) -le $tStart } | Select-Object -Last 1
        $turnLine = Get-Lines $log2 "turn conversation=$conv2 " | Where-Object { (Get-Time $_) -ge $tStart } | Select-Object -First 1
        $during = @(Get-Lines $log2 "INFO app\.(graph|context): .*conversation=$conv2\b" |
            Where-Object { (Get-Time $_) -gt $tStart -and (Get-Time $_) -lt $tDone -and $_ -notmatch 'summary ' })
        Say "trigger:      $trigLine"
        Say "start:        $startLine"
        foreach ($d in $during) { Say "during:       $(if ($d.Length -gt 160) { $d.Substring(0, 160) + '...' } else { $d })" }
        Say "summary done: $doneLine"
        Say "turn done:    $(if ($turnLine.Length -gt 120) { $turnLine.Substring(0, 120) + '...' } else { $turnLine }) ... $([regex]::Match($turnLine, 'latency_ms=\S+').Value)"
        $progressed = $during.Count -gt 0 -or ($turnLine -and (Get-Time $turnLine) -gt $tStart)
        # Turns of this conversation that finished before any summary started (no summary running).
        $firstStart = Get-Time (Get-Lines $log2 "summary start conversation=$conv2 " | Select-Object -First 1)
        $quiet = @(Get-Lines $log2 "turn conversation=$conv2 " | Where-Object { (Get-Time $_) -lt $firstStart } |
            ForEach-Object { [int][regex]::Match($_, 'latency_ms=(\d+)').Groups[1].Value })
        $maxQuiet = ($quiet | Measure-Object -Maximum).Maximum
        $latency = [int][regex]::Match($turnLine, 'latency_ms=(\d+)').Groups[1].Value
        $summaryMs = [regex]::Match($doneLine, 'latency_ms=(\d+)').Groups[1].Value
        Say ("turn latency_ms={0}; slowest of the {1} earlier turns without a summary running: {2}; summary latency_ms={3}" -f $latency, $quiet.Count, $maxQuiet, $summaryMs)
        Check "seg2 triggering turn kept running during the summary ($($during.Count) turn log lines between summary start and done)" $progressed
        Check "seg2 triggering turn not slowed down (latency_ms $latency <= slowest earlier turn $maxQuiet)" ($quiet.Count -gt 0 -and $latency -le $maxQuiet)
    } else {
        Check "seg2 summary non-blocking" $false "no trigger/done pair to compare"
    }

    Say ""
    Say "--- recall question"
    $r = Invoke-Turn $turns.recall $conv2
    $n++
    Show-Turn $n $turns.recall $r -Full
    Show-NewCascade $log2
    $hasOrder = $r.Answer -match [regex]::Escape($turns.order_id)
    $keywordHit = @($turns.recall_keywords | Where-Object { $r.Answer -match [regex]::Escape($_) })
    Check "seg2 recall answer names order $($turns.order_id)" $hasOrder
    Check "seg2 recall answer names the request" ($keywordHit.Count -gt 0) ("matched: " + ($keywordHit -join ","))
    Start-Sleep -Seconds 1
    $recallHist = Get-Records $log2 | Where-Object { $_ -match "^\S+ \S+ INFO app.context: history_ctx conversation=$conv2 " } | Select-Object -Last 1
    $l1 = ($recallHist -split "`n")[0]
    Check "seg2 recall turn sees the summary" ([bool]($l1 -and $l1 -notmatch "summary_chars=0 ")) (($l1 -split " window_msgs")[0])
    # Since ch09 history_ctx logs only the window's shape (no text), so "layer 1 no longer holds turn 1" cannot be read
    # from the log any more; the recall answer above (order id + request keyword) is the evidence that the summary carried it.
    Say ""

    # ===========================================================================================================
    Say "=== ch07-3) Greppable context lines (acceptance 4): Select-String model_ctx / history_ctx in $WorkDir/seg2-demo/app.log ==="
    # Same match as Select-String on the header line; read through Get-Lines because the server still holds the file.
    $mc = (Get-Lines $log2 "model_ctx conversation=$conv2 ").Count
    $hc = (Get-Lines $log2 "history_ctx conversation=$conv2 ").Count
    Say "model_ctx records: $mc   history_ctx records: $hc   (turns: $n)"
    Check "seg3 history_ctx once per turn" ($hc -eq $n) "$hc vs $n turns"
    Check "seg3 model_ctx present" ($mc -gt 0)
    foreach ($kind in "history_ctx", "model_ctx") {
        $rec = Get-Records $log2 | Where-Object { $_ -match "^\S+ \S+ INFO app.context: $kind conversation=$conv2 " } | Select-Object -Last 1
        Say ""
        Say "--- last $kind record (recall turn), first 30 lines, each cut to 220 chars:"
        foreach ($line in ($rec -split "`n" | Select-Object -First 30)) {
            Say $(if ($line.Length -gt 220) { $line.Substring(0, 220) + "..." } else { $line })
        }
    }
    Say ""
} finally {
    Stop-DemoServer $server
}

Say "=== Result ==="
if ($failures.Count) {
    Say "FAILED checks: $($failures -join '; ')"
    exit 1
}
Say "all checks passed"
