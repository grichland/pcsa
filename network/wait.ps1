# Wait for a run.ps1 job, at most $Seconds, then print the log's tail: wait.ps1 <log> [seconds] [lines]
param([Parameter(Mandatory)][string]$Log, [int]$Seconds = 110, [int]$Tail = 15)
$end = (Get-Date).AddSeconds($Seconds)
while ((Get-Date) -lt $end) {
    if ((Test-Path $Log) -and (Select-String -Path $Log -Pattern '^\[exit ' -Quiet)) { break }
    Start-Sleep -Seconds 2
}
if (Test-Path $Log) { Get-Content $Log -Tail $Tail -Encoding utf8 } else { "no log yet: $Log" }
