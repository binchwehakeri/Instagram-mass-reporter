# Makes the trading worker start automatically when you sign in to Windows.
#   .\install_autostart.ps1           turn auto-start on
#   .\install_autostart.ps1 -Remove   turn auto-start off
param([switch]$Remove)

$startup  = [Environment]::GetFolderPath('Startup')
$shortcut = Join-Path $startup 'Trading Worker.lnk'
$launcher = Join-Path $PSScriptRoot 'run_worker.bat'

if ($Remove) {
    if (Test-Path $shortcut) {
        Remove-Item $shortcut
        Write-Host 'Auto-start is OFF. The worker will no longer start with Windows.'
    } else {
        Write-Host 'Auto-start was not on. Nothing to remove.'
    }
    return
}

if (-not (Test-Path $launcher)) {
    Write-Host "Cannot find run_worker.bat next to this script ($PSScriptRoot)."
    exit 1
}

$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($shortcut)
$link.TargetPath = $launcher
$link.WorkingDirectory = $PSScriptRoot
$link.WindowStyle = 7          # start minimized
$link.Description = 'Claude trading worker'
$link.Save()

Write-Host 'Auto-start is ON.'
Write-Host 'The worker will start minimized each time you sign in to Windows.'
Write-Host "Shortcut created: $shortcut"
Write-Host 'To turn it off:  .\install_autostart.ps1 -Remove'
