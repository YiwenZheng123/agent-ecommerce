# Chapter 9 demo: observability + data flywheel, end to end (acceptance order 1-8 of the ch09 plan, Task 16).
# Self-contained: starts its own server on -Port (default 8017, a dev server on 8000 is left alone) with LOG_DIR and
# CHECKPOINT_DB_PATH under -WorkDir, and stops it afterwards.
# Prerequisites: make db-up, make db-migrate-ch09, make lf-up (Langfuse on 127.0.0.1:3100, LANGFUSE_ENABLED=true in .env),
# KB vectorized, models on the GPU. Run from the repo root (make demo-ch09 does this):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/demo_ch09.ps1 -OutFile dev-notes/ch09-demo-output.txt
# Rerun note: the step-1 question is approved into the KB, so a rerun needs a fresh out-of-KB question and its fact:
#   -GapQuestion "..." -ApprovedAnswer "..." -Fact "..." (make demo-ch09 uses the defaults only for the first run).
# Writes to the dev DB on purpose: one knowledge_base row, one review_queue status change, one eval_runs row.
#   1  an out-of-KB knowledge question gets the fallback reply
#   2  the flywheel puts it into the review queue (matched by originals[].raw_question, not by normalized text)
#   3  approve with a short answer carrying a distinctive fact (vectorized -> retrieval-only eval run queued)
#   4  the retrieval-only eval run lands in eval_runs
#   5  same question in a NEW conversation -> the reply contains the approved fact
#   6  thumbs-down on a different, normal answer -> its pool row shows up in the pending queue
#   7  make lf-tokens     8  make eval-trend (>= 2 runs)
# Only English text here, so this file stays ASCII.
param(
    [int]$Port = 8017,
    [string]$WorkDir = ".scratch/ch09-demo",
    [string]$OutFile = "",
    [int]$QueueTimeoutSeconds = 240,
    [int]$EvalTimeoutSeconds = 1500,
    # The step-1/5 question is approved into the KB, so every rerun needs a FRESH out-of-KB question (and its fact).
    [string]$GapQuestion = "Can you deliver to a PO box address?",
    [string]$ApprovedAnswer = "Yes. We ship to PO boxes through USPS only, for orders up to 61 USD.",
    [string]$Fact = "61"
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$utf8 = New-Object System.Text.UTF8Encoding($false)
$root = (Get-Location).Path
$base = "http://127.0.0.1:$Port"
$userId = "demo-user"
# A fresh out-of-KB question (not gift wrapping, which is already an old gap) and the fact the reviewer approves.
$gapQuestion = $GapQuestion
$approvedAnswer = $ApprovedAnswer
$fact = $Fact
$normalQuestion = "How long do I have to return a damaged item?"
# review_status values are Chinese; built from code points so this file stays ASCII.
$statusPending = "$([char]0x5F85)$([char]0x5BA1)"
$statusApproved = "$([char]0x901A)$([char]0x8FC7)"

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
function Cut([string]$s, [int]$n = 160) {
    $s = $s -replace "\s+", " "
    if ($s.Length -gt $n) { $s.Substring(0, $n) + "..." } else { $s }
}

function Start-DemoServer([string]$name) {
    $dir = Join-Path $root (Join-Path $WorkDir $name)
    New-Item -ItemType Directory -Force $dir | Out-Null
    Remove-Item (Join-Path $dir "*") -Force -ErrorAction SilentlyContinue
    $vars = @{ LOG_DIR = $dir; CHECKPOINT_DB_PATH = (Join-Path $dir "checkpoints.sqlite") }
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
        if ($code -eq "200") { return @{ Process = $proc; Dir = $dir } }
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

function Invoke-Api([string]$method, [string]$path, $body = $null) {
    $curlArgs = @("-s", "--max-time", "60", "-X", $method, "$base$path", "-H", "Content-Type: application/json")
    $tmp = $null
    if ($null -ne $body) {
        $tmp = [System.IO.Path]::GetTempFileName()
        [System.IO.File]::WriteAllText($tmp, ($body | ConvertTo-Json -Compress), $utf8)
        $curlArgs += @("--data-binary", "@$tmp")
    }
    $raw = (& curl.exe @curlArgs) -join "`n"
    if ($tmp) { Remove-Item $tmp -ErrorAction SilentlyContinue }
    return ($raw | ConvertFrom-Json)
}

# One streamed turn: Answer / ConversationId / MessageId / Errors.
function Invoke-Turn([string]$message, $conversationId) {
    $body = @{ conversation_id = $conversationId; user_id = $userId; message = $message } | ConvertTo-Json -Compress
    $path = [System.IO.Path]::GetTempFileName()
    [System.IO.File]::WriteAllText($path, $body, $utf8)
    $raw = (curl.exe -s -N --max-time 300 -X POST "$base/api/chat/stream" -H "Content-Type: application/json" --data-binary "@$path") -join "`n"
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
    return @{
        Answer = $answer
        ConversationId = $(if ($conv) { $conv.Data.conversation_id } else { $null })
        MessageId = $(if ($done -and $done.Data.PSObject.Properties.Name -contains "message_id") { $done.Data.message_id } else { $null })
        Errors = @($events | Where-Object { $_.Name -eq "error" })
    }
}

# Polls the pending queue until some gap's detail has an original with raw_question == $question (or, when $poolId is
# given, with id == $poolId: originals ids are pool-row ids, so this ties the match to this run); returns the detail.
function Find-Gap([string]$question, [int]$timeoutSeconds, $poolId = $null) {
    $deadline = (Get-Date).AddSeconds($timeoutSeconds)
    $status = [uri]::EscapeDataString($statusPending)
    while ((Get-Date) -lt $deadline) {
        foreach ($row in @(Invoke-Api GET "/api/review/queue?status=$status")) {
            $d = Invoke-Api GET "/api/review/queue/$($row.id)"
            $hit = if ($null -ne $poolId) { $d.originals | Where-Object { $_.id -eq $poolId } } else { $d.originals | Where-Object { $_.raw_question -eq $question } }
            if (@($hit).Count -gt 0) { return $d }
        }
        Start-Sleep -Seconds 4
    }
    return $null
}

$server = $null
try {
    Say "=== ch09 demo: observability + data flywheel (server on $base, logs under $WorkDir/run) ==="
    $server = Start-DemoServer "run"
    $queueBefore = @(Invoke-Api GET "/api/review/queue").Count
    $runsBefore = @(Invoke-Api GET "/api/review/eval-runs").Count
    Say "queue rows before: $queueBefore; eval runs before: $runsBefore"
    Say ""

    # 1 ---------------------------------------------------------------------------------------------------------
    Say "=== 1) out-of-KB question -> fallback reply ==="
    Say "question: $gapQuestion"
    $r1 = Invoke-Turn $gapQuestion $null
    Say "bot: $(Cut $r1.Answer)"
    Check "1 fallback reply, no error event" ($r1.Answer -match "couldn't find reliable information" -and $r1.Errors.Count -eq 0)
    Say ""

    # 2 ---------------------------------------------------------------------------------------------------------
    Say "=== 2) flywheel puts the question into the review queue (matched by originals[].raw_question) ==="
    $gap = Find-Gap $gapQuestion $QueueTimeoutSeconds
    Check "2 gap found in the pending queue" ($null -ne $gap)
    if ($null -eq $gap) { throw "gap not found within ${QueueTimeoutSeconds}s" }
    $orig = $gap.originals | Where-Object { $_.raw_question -eq $gapQuestion } | Select-Object -First 1
    $snap = $orig.retrieved_chunks
    Say "gap id=$($gap.id) normalized: $($gap.normalized_question) (occurrence_count=$($gap.occurrence_count))"
    Say "original raw_question: $($orig.raw_question)"
    Say "snapshot: query=$($snap.query) confidence=$($snap.confidence) items=$(@($snap.items).Count)"
    foreach ($it in @($snap.items | Select-Object -First 3)) {
        Say ("  rank={0} chunk_id={1} section={2} rerank={3} retrieval={4}" -f $it.rank, $it.chunk_id, $it.section_path, $it.rerank_score, $it.retrieval_score)
    }
    Check "2 snapshot present with retrieved items" (@($snap.items).Count -gt 0)
    Say ""

    # 3 ---------------------------------------------------------------------------------------------------------
    Say "=== 3) approve with a distinctive answer ==="
    Say "approved_answer: $approvedAnswer"
    $app = Invoke-Api POST "/api/review/queue/$($gap.id)/approve" @{ approved_answer = $approvedAnswer }
    Say "response: status=$($app.status) inserted=$($app.inserted) duplicates=$($app.duplicates) vectorized=$($app.vectorized) note=$($app.note)"
    Check "3 approved and vectorized" ($app.status -eq $statusApproved -and $app.vectorized -eq $true)
    Say ""

    # 4 ---------------------------------------------------------------------------------------------------------
    Say "=== 4) retrieval-only eval run lands in eval_runs (timeout ${EvalTimeoutSeconds}s) ==="
    $t0 = Get-Date
    $runs = @()
    while (((Get-Date) - $t0).TotalSeconds -lt $EvalTimeoutSeconds) {
        $runs = @(Invoke-Api GET "/api/review/eval-runs")
        if ($runs.Count -gt $runsBefore) { break }
        Start-Sleep -Seconds 10
    }
    $new = $runs | Select-Object -Last 1
    Say ("eval runs: {0} -> {1} after {2}s" -f $runsBefore, $runs.Count, [int]((Get-Date) - $t0).TotalSeconds)
    if ($runs.Count -gt $runsBefore) {
        Say ("new run id={0} triggered_by={1} dataset_size={2} retrieval_only={3} recall_at_5={4} recall_at_10={5} mrr={6}" -f `
            $new.id, $new.triggered_by, $new.dataset_size, $new.metrics.retrieval_only, $new.metrics.recall_at_5, $new.metrics.recall_at_10, $new.metrics.mrr)
    }
    Check "4 eval_runs grew by one, retrieval-only" ($runs.Count -eq $runsBefore + 1 -and $new.metrics.retrieval_only -eq $true)
    Say ""

    # 5 ---------------------------------------------------------------------------------------------------------
    Say "=== 5) same question in a NEW conversation -> reply carries the approved fact ==="
    $r5 = Invoke-Turn $gapQuestion $null
    Say "new conversation: $($r5.ConversationId) (first was $($r1.ConversationId))"
    Say "bot: $(Cut $r5.Answer 300)"
    # Whitespace-tolerant (the streamed text may carry U+00A0 / U+202F) and word-bounded fact match.
    $answer5 = [regex]::Replace($r5.Answer, "[\u00a0\u202f\s]+", " ")
    $factPattern = "(?<![\w.])" + ([regex]::Escape(([regex]::Replace($fact, "[\u00a0\u202f\s]+", " ")))).Replace("\ ", "\s+") + "(?!\w|\.\d)"
    Check "5 reply contains the approved fact ($fact)" ($answer5 -match $factPattern -and $r5.Errors.Count -eq 0 -and $r5.ConversationId -ne $r1.ConversationId)
    Say ""

    # 6 ---------------------------------------------------------------------------------------------------------
    Say "=== 6) thumbs-down on a normal answer -> pending queue ==="
    Say "question: $normalQuestion"
    $r6 = Invoke-Turn $normalQuestion $null
    Say "bot: $(Cut $r6.Answer)"
    Say "message_id=$($r6.MessageId)"
    $fb = Invoke-Api POST "/api/conversations/$($r6.ConversationId)/feedback" @{ user_id = $userId; message_id = $r6.MessageId; rating = "down" }
    Say "feedback: pooled=$($fb.pooled) pool_id=$($fb.pool_id)"
    Check "6 feedback pooled" ($fb.pooled -eq $true)
    $gap6 = if ($fb.pool_id) { Find-Gap $normalQuestion $QueueTimeoutSeconds $fb.pool_id } else { $null }
    Check "6 this run's thumbs-down pool row (id=$($fb.pool_id)) shows up in a pending gap" ($null -ne $gap6) $(if ($gap6) { "gap id=$($gap6.id) occurrence_count=$($gap6.occurrence_count)" })
    Say ""

    # 7, 8 ------------------------------------------------------------------------------------------------------
    Say "=== 7) make lf-tokens ==="
    $ErrorActionPreference = "Continue"  # make/uv write warnings to stderr; PowerShell 5.1 would turn them into errors
    try {
    $out7 = (& make --no-print-directory lf-tokens 2>&1 | ForEach-Object { "$_" })
    $code7 = $LASTEXITCODE
    foreach ($l in ($out7 | Select-Object -First 40)) { Say $l }
    Check "7 lf-tokens exited cleanly with at least one intent row" ($code7 -eq 0 -and @($out7 | Where-Object { $_ -match "^\| [a-z_]+ \| \d+ \|" }).Count -ge 1)
    Say ""
    Say "=== 8) make eval-trend ==="
    $out8 = (& make --no-print-directory eval-trend 2>&1 | ForEach-Object { "$_" })
    $code8 = $LASTEXITCODE
    foreach ($l in $out8) { Say $l }
    Check "8 eval-trend exited cleanly" ($code8 -eq 0)
    } finally { $ErrorActionPreference = "Stop" }
    $runsNow = @(Invoke-Api GET "/api/review/eval-runs").Count
    Check "8 at least 2 runs in the trend (full + retrieval-only)" ($runsNow -ge 2) "$runsNow runs"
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
