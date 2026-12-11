[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments)]
    [string[]]$ColconArgs = @()
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$vswhere = (Get-Command vswhere.exe -ErrorAction Stop).Source
$installation = & $vswhere -latest -products * -property installationPath
if (-not $installation) {
    throw 'Visual Studio Build Tools 2022 were not found.'
}
$developerCommand = Join-Path $installation 'Common7/Tools/VsDevCmd.bat'
if (-not (Test-Path -LiteralPath $developerCommand -PathType Leaf)) {
    throw "VsDevCmd.bat not found under $installation"
}

$argsText = ($ColconArgs | ForEach-Object { '"' + ($_ -replace '"', '""') + '"' }) -join ' '
$command = "call `"$developerCommand`" -arch=x64 -host_arch=x64 && colcon build --merge-install $argsText"
& cmd.exe /d /c $command
if ($LASTEXITCODE -ne 0) {
    throw "colcon build failed with exit code $LASTEXITCODE"
}
