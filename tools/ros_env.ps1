# Usage (PowerShell): . .\tools\ros_env.ps1
# Activates the pixi ROS Jazzy env (default C:\rj) and the workspace install overlay.
param([string]$PixiProject = $(if ($env:ROS_PIXI_PROJECT) { $env:ROS_PIXI_PROJECT } else { 'C:\rj' }))

$pixiBin = Join-Path $env:USERPROFILE '.pixi\bin'
if ($env:Path -notlike "*$pixiBin*") { $env:Path += ";$pixiBin" }

# The RoboStack activate script calls a Library\local_setup.ps1 that does not exist; ignore that error.
$hook = pixi shell-hook --manifest-path (Join-Path $PixiProject 'pixi.toml') --shell powershell | Out-String
& { $ErrorActionPreference = 'SilentlyContinue'; Invoke-Expression $hook } 2>$null

$ws = Split-Path -Parent $PSScriptRoot
$overlay = Join-Path $ws 'install\local_setup.ps1'
if (Test-Path $overlay) { . $overlay } else { Write-Host "No install overlay yet. Run: colcon build --merge-install" }
