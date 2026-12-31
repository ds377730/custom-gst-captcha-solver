$ErrorActionPreference = 'Stop'
$repoDir = $PSScriptRoot
$outFile = "$repoDir\logs\server.out.log"
$errFile = "$repoDir\logs\server.err.log"
$pidFile = "$repoDir\logs\server.pid"
$null = New-Item -ItemType Directory -Path (Split-Path $outFile) -Force

# Stop any previously started instance
if (Test-Path $pidFile) {
    $oldPid = Get-Content $pidFile
    try { Stop-Process -Id $oldPid -ErrorAction Stop } catch {}
    Remove-Item $pidFile -ErrorAction SilentlyContinue
}

$nodeExe = (Get-Command node.exe -ErrorAction Stop).Source
$proc = Start-Process -FilePath $nodeExe `
    -ArgumentList "server.js" `
    -WorkingDirectory $repoDir `
    -PassThru -NoNewWindow `
    -RedirectStandardOutput $outFile `
    -RedirectStandardError $errFile

Set-Content -Path $pidFile -Value $proc.Id
"CAPTCHA labeling server started PID $($proc.Id)"
"Stdout: $outFile"
"Stderr: $errFile"
"Dashboard: http://127.0.0.1:8767/"
