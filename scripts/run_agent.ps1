# Launches the Ranked Singles agent: checks the phone, opens a phone mirror and the dashboard, then runs `pcsa run`.
# Usage (from any folder):  powershell -ExecutionPolicy Bypass -File <repo>\scripts\run_agent.ps1
# Before starting: phone on USB with debugging on, the game open on the Ranked Singles lobby ("Begin Matchmaking").
# Every agent setting (battles, seed, run name, player) is in config\agent.yaml; $Overrides changes some of them
# for this launch only.
# ============================== SETTINGS (edit these) ==============================
$Config     = "config/agent.yaml" # agent and player settings
$Overrides  = @()                 # one-off settings, e.g. @("run.battles=25", "run.seed=7")
$Watch      = $true               # $true opens the read-only dashboard (pcsa watch) on this run in a second window
$Mirror     = $true               # view-only phone mirror window (scrcpy) beside the run; skipped with a warning without scrcpy
$Resume     = ""                  # an existing run folder to continue, or "" for a new run
# ===================================================================================

$ErrorActionPreference = "Stop"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo

# Leftovers from a run that ended abruptly: a phone agent started from THIS repo's venv would still hold pcsa.exe
# (so the environment cannot be synced). Only processes whose executable is in this repo's .venv\Scripts count, so
# a command started from another checkout is left alone, whatever folder it names. Other commands (pcsa train ...)
# are left alone. With $Watch on, a dashboard left over from an earlier launch is stopped too (it would keep port
# 8765), and so is a dashboard waiter window still waiting for its run folder; with it off, dashboards are left alone.
$Scripts = Join-Path $Repo ".venv\Scripts"
$Pcsa = Join-Path $Scripts "pcsa.exe"
$venvExes = @("pcsa.exe", "python.exe", "pythonw.exe") | ForEach-Object { (Join-Path $Scripts $_).ToLowerInvariant() }
$commands = if ($Watch) { "(run|watch)" } else { "run" }
$agentPattern = "(pcsa(\.exe)?""?|-m\s+pcsa\.cli)\s+$commands\b"
$waiterPattern = [regex]::Escape("& '$Pcsa' watch")  # the waiter window this script starts below
$processes = @(Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine })
function Test-VenvExe($p) { $p.ExecutablePath -and $venvExes -contains $p.ExecutablePath.ToLowerInvariant() }
$leftovers = @($processes | Where-Object { (Test-VenvExe $_) -and $_.CommandLine -match $agentPattern })
if ($Watch) {
    $leftovers += @($processes | Where-Object { $_.Name -eq "powershell.exe" -and $_.CommandLine -match $waiterPattern })
}
foreach ($p in $leftovers) {
    $shown = $p.CommandLine.Substring(0, [Math]::Min(100, $p.CommandLine.Length))
    Write-Host "Stopping leftover process $($p.ProcessId): $shown"
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
if ($leftovers.Count -gt 0) {
    Start-Sleep -Seconds 2
    # The CG server of a stopped `pcsa run` exits when its stdin closes; one whose parent is gone and that is still
    # running (busy loading or deciding) is stopped here, by the same executable rule.
    $alive = @(Get-CimInstance Win32_Process | ForEach-Object { $_.ProcessId })
    $orphans = @(Get-CimInstance Win32_Process | Where-Object {
        $_.CommandLine -and (Test-VenvExe $_) -and $_.CommandLine -match "-m\s+pcsa\.cg\.serve\b" -and $alive -notcontains $_.ParentProcessId
    })
    foreach ($p in $orphans) {
        Write-Host "Stopping leftover CG server $($p.ProcessId)"
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
    }
}

# Runner: sync the environment with uv when it is installed, then launch the project's own executable directly.
# (Launching through `uv run` is what fails with "Access is denied" when something still holds pcsa.exe.)
# --extra torch always: lookahead's scorer (pcsa.network.scorer) needs it, and other projects that use this venv need torch kept.
$Uv = Get-Command uv -ErrorAction SilentlyContinue
if ($Uv) {
    & $Uv.Source sync --inexact --extra torch --quiet
    if ($LASTEXITCODE -ne 0) { Write-Host "uv sync failed; continuing with the existing environment" }
}
if (-not (Test-Path -LiteralPath $Pcsa)) { throw "pcsa.exe not found at $Pcsa. Run: winget install astral-sh.uv; uv sync --inexact --extra torch; uv run pcsa setup" }

# Phone: exactly one authorized device, with the game in front and no screen sharing stealing taps.
$Adb = Join-Path $Repo ".tools\adb\adb.exe"
if (-not (Test-Path -LiteralPath $Adb)) { throw "adb not found at $Adb. Run: uv run pcsa setup" }
$devices = & $Adb devices | Select-String "\tdevice$"
if (@($devices).Count -ne 1) { throw "Expected one authorized ADB device, found $(@($devices).Count). Connect and authorize the phone." }
$Serial = ($devices[0] -split "`t")[0]
Write-Host "Phone: $Serial"
$focus = (& $Adb shell dumpsys window | Select-String "mCurrentFocus=Window" | Select-Object -First 1) -as [string]
if ($focus -notmatch "pokemonchampions") { throw "The game is not in front ($focus). Open it on Begin Matchmaking." }
if ((& $Adb shell dumpsys window windows | Select-String "WakeLockScreenLayout")) {
    throw "Link to Windows screen sharing is blocking taps. Stop it (notification shade or Phone Link) and retry."
}

# Then the agent's own check: the device answers and the current screen is classified (no taps).
$checkArguments = @("check", "--config", $Config)
foreach ($setting in $Overrides) { $checkArguments += @("--set", $setting) }
$ErrorActionPreference = "Continue"  # Python logs to stderr; Windows PowerShell would treat each line as an error
& $Pcsa @checkArguments 2>&1 | ForEach-Object { "$_" } | Out-Host
$checkCode = $LASTEXITCODE
$ErrorActionPreference = "Stop"
if ($checkCode -ne 0) { throw "pcsa check failed (exit $checkCode). Connect and authorize the phone, open the game, and retry." }

# Arguments for `pcsa run`.
$arguments = @("run", "--config", $Config)
foreach ($setting in $Overrides) { $arguments += @("--set", $setting) }
$resumeDir = if ($Resume) { (Resolve-Path $Resume).Path.TrimEnd('\') } else { $null }
if ($resumeDir) { $arguments += @("--resume", $resumeDir) }

# Phone mirror windows this script opened in an earlier launch are closed first: only scrcpy.exe processes started
# with this script's own window title argument (never another scrcpy, and not the agent's own video stream, which
# runs no scrcpy.exe). On 8 Dec 2026 two such windows were alive, both able to send clicks and keys to the phone,
# while choices the agent never tapped were played (run 20261207-211628-run battle 1).
$MirrorTitle = "pcsa phone"
$mirrorPattern = '--window-title\s+"' + [regex]::Escape($MirrorTitle) + '"'
$mirrors = @(Get-CimInstance Win32_Process -Filter "Name = 'scrcpy.exe'" | Where-Object { $_.CommandLine -match $mirrorPattern })
foreach ($p in $mirrors) {
    Write-Host "Closing the earlier phone mirror (scrcpy process $($p.ProcessId))"
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}

if ($Mirror) {
    # Phone mirror: `pcsa setup` installs the pinned scrcpy release into .tools\scrcpy\ (scrcpy.exe next to its
    # scrcpy-server); a scrcpy on PATH is the fallback. It runs as its own process and never blocks or fails the run.
    $Scrcpy = Join-Path $Repo ".tools\scrcpy\scrcpy.exe"
    if (-not (Test-Path -LiteralPath $Scrcpy)) {
        $found = Get-Command scrcpy -ErrorAction SilentlyContinue
        if ($found) { $Scrcpy = $found.Source } else { $Scrcpy = $null }
    }
    if (-not $Scrcpy) {
        Write-Host "Mirror skipped: scrcpy not found (.tools\scrcpy\scrcpy.exe or on PATH). Run: uv run pcsa setup. Set `$Mirror = `$false to silence this."
    } else {
        # scrcpy ships its own adb; a different adb version would restart the ADB server under the agent.
        # ADB is scrcpy's environment variable for the adb executable to use, so it shares the repo's one.
        $env:ADB = $Adb
        # Start-Process joins -ArgumentList with spaces and does not quote, so the title carries its own quotes;
        # unquoted, scrcpy sees "phone" as a stray argument and exits at once.
        # --no-control: the window only shows the phone. A click, a key or the pointer over it sends nothing, so
        # the agent's taps are the only input from this computer.
        $mirrorArguments = @("--serial", $Serial, "--window-title", "`"$MirrorTitle`"", "--no-audio", "--no-control")
        Start-Process -FilePath $Scrcpy -ArgumentList $mirrorArguments -WorkingDirectory $Repo | Out-Null
        Write-Host "Mirror (view only): $Scrcpy"
    }
}

$started = Get-Date
if ($Watch) {
    # A second window waits for this run's folder to appear (a resumed run's folder already exists), then opens
    # the dashboard on it. If port 8765 is still held by something else, the dashboard takes the next free port.
    $port = 8765
    while (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { $port++ }
    if ($port -ne 8765) { Write-Host "Port 8765 is busy; the dashboard will use port $port" }
    $runsDir = Join-Path $Repo "output\runs"
    $wanted = "`$_.CreationTime -gt [datetime]'$($started.ToString('o'))'"
    if ($resumeDir) {
        $runsDir = Split-Path -Parent $resumeDir
        $wanted = "`$_.FullName -eq '$($resumeDir.Replace("'", "''"))'"
    }
    $script = "while (`$true) { `$d = Get-ChildItem -LiteralPath '$runsDir' -Directory -ErrorAction SilentlyContinue | " +
              "Where-Object { $wanted -and (Test-Path (Join-Path `$_.FullName 'events.jsonl')) } | " +
              "Sort-Object CreationTime | Select-Object -Last 1; if (`$d) { & '$Pcsa' watch --port $port --run `"`$(`$d.FullName)`"; break }; Start-Sleep 2 }"
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", $script) `
        -WorkingDirectory $Repo -WindowStyle Minimized | Out-Null
    Write-Host "Dashboard: http://127.0.0.1:$port/ (opens when the run folder appears)"
}

# Python logs to stderr; Windows PowerShell would treat each such line as an error.
$ErrorActionPreference = "Continue"
Write-Host "Starting: $Pcsa $($arguments -join ' ')"
& $Pcsa @arguments 2>&1 | ForEach-Object { "$_" } | Out-Host
$exitCode = $LASTEXITCODE
Write-Host ("Agent finished with exit code {0} after {1:N0} minutes. Runs: {2}" -f $exitCode, ((Get-Date) - $started).TotalMinutes, (Join-Path $Repo "output\runs"))
exit $exitCode
