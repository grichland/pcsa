# A job in its own window with a log: run.ps1 <name> <program> <arguments...>
# Prints the log path. The window closes when the job ends; the log's last line is "[exit N]".
# No param block: every argument after the program, dashes included, goes to the program untouched.
$Name, $Program = $args[0], $args[1]
$Rest = @()
for ($i = 2; $i -lt $args.Count; $i++) {
    # PowerShell makes a,b an array: it goes on as the one argument "a,b"
    if ($args[$i] -is [array]) { $Rest += ($args[$i] -join ",") } else { $Rest += [string]$args[$i] }
}
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$logs = Join-Path $here "logs"
New-Item -ItemType Directory -Force $logs | Out-Null
$log = Join-Path $logs ("$Name-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".log")
if ($Program -eq "python") { $Program = Join-Path (Split-Path -Parent $here) ".venv\Scripts\python.exe" }  # pcsa's environment
$quoted = (@($Rest) | Where-Object { $_ -ne $null } | ForEach-Object { "'" + ($_ -replace "'", "''") + "'" }) -join " "
$body = @"
`$host.UI.RawUI.WindowTitle = 'pcsa network: $Name'
Set-Location '$here'
`$env:PYTHONIOENCODING = 'utf-8'
`$env:PYTHONUNBUFFERED = '1'
& '$Program' $quoted 2>&1 | ForEach-Object { `$_; Add-Content -Path '$log' -Value "`$_" -Encoding utf8 }
Add-Content -Path '$log' -Value "[exit `$LASTEXITCODE]" -Encoding utf8
"@
$enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($body))
Start-Process powershell -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", $enc | Out-Null
$log
