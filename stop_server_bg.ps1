$repoDir = $PSScriptRoot
$pidFile = "$repoDir\logs\server.pid"
if (Test-Path $pidFile) {
    $procId = Get-Content $pidFile
    Stop-Process -Id $procId -ErrorAction SilentlyContinue
    Remove-Item $pidFile -ErrorAction SilentlyContinue
    "CAPTCHA labeling server (PID $procId) stopped."
} else {
    "No server.pid found - nothing to stop."
}
