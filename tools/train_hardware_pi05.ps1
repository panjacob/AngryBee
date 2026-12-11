[CmdletBinding()]
param(
    [int]$Steps = 1000,
    [int]$BatchSize = 1,
    [string]$DatasetRoot = 'Recordings/datasets/hardware_joint4_grip',
    [string]$DatasetRepoId = 'local/angrybee_joint4_grip',
    [string]$OutputDir = 'Recordings/runs/hardware_pi05',
    [string]$BaseDir = 'Recordings/models/pi05_base',
    [string]$Python = '.venv-vla/Scripts/python.exe',
    [switch]$PrepareOnly
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

function Resolve-RequiredFile([string]$Path, [string]$Description) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$Description not found: $Path"
    }
    return (Resolve-Path -LiteralPath $Path).Path
}

$pythonPath = Resolve-RequiredFile $Python 'Pi0.5 Python environment'
$hfPath = Join-Path (Split-Path -Parent $pythonPath) 'hf.exe'
if (-not (Test-Path -LiteralPath $hfPath -PathType Leaf)) {
    throw "Hugging Face CLI not found: $hfPath"
}
New-Item -ItemType Directory -Force -Path $BaseDir | Out-Null
$basePath = (Resolve-Path -LiteralPath $BaseDir).Path
$tokenizerPath = Join-Path $basePath 'paligemma_tokenizer.model'

if (-not (Test-Path -LiteralPath $tokenizerPath)) {
    $partialPath = "$tokenizerPath.part"
    Invoke-WebRequest -Uri 'https://storage.googleapis.com/big_vision/paligemma_tokenizer.model' -OutFile $partialPath
    Move-Item -LiteralPath $partialPath -Destination $tokenizerPath -Force
}

& $hfPath download lerobot/pi05_base config.json policy_preprocessor.json policy_postprocessor.json `
    --local-dir $basePath
if ($LASTEXITCODE -ne 0) { throw 'Failed to download Pi0.5 configuration.' }

& $pythonPath tools/prepare_gazebo_pi05_tokenizer.py $basePath
if ($LASTEXITCODE -ne 0) { throw 'Failed to prepare the Pi0.5 tokenizer.' }

$weightsPath = Join-Path $basePath 'model.safetensors'
if (-not (Test-Path -LiteralPath $weightsPath)) {
    & $hfPath download lerobot/pi05_base model.safetensors --local-dir $basePath
    if ($LASTEXITCODE -ne 0) { throw 'Failed to download Pi0.5 base weights.' }
}

if ($PrepareOnly) {
    Write-Host "Pi0.5 base is ready at $basePath"
    exit 0
}

$datasetPath = Resolve-Path -LiteralPath $DatasetRoot
$outputPath = (Resolve-Path -LiteralPath (Split-Path -Parent $OutputDir) -ErrorAction SilentlyContinue)
if (-not $outputPath) { New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutputDir) | Out-Null }

& $pythonPath -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else "CUDA is required for Pi0.5 training.")'
if ($LASTEXITCODE -ne 0) { throw 'CUDA is unavailable in the Pi0.5 Python environment.' }

& $pythonPath tools/load_gazebo_pi05.py `
    "--dataset.repo_id=$DatasetRepoId" `
    "--dataset.root=$datasetPath" `
    --dataset.video_backend=pyav `
    --policy.type=pi05 `
    "--policy.pretrained_path=$basePath" `
    --policy.device=cuda `
    --policy.dtype=bfloat16 `
    --policy.freeze_vision_encoder=true `
    --policy.train_expert_only=true `
    --policy.gradient_checkpointing=true `
    --policy.push_to_hub=false `
    "--batch_size=$BatchSize" `
    --num_workers=0 `
    "--steps=$Steps" `
    --save_freq=0 `
    --log_freq=10 `
    "--output_dir=$OutputDir"
$trainExitCode = $LASTEXITCODE
if ($trainExitCode -ne 0) {
    $lastCheckpoint = Join-Path $OutputDir 'checkpoints/last'
    $savedCheckpoint = Get-ChildItem (Join-Path $OutputDir 'checkpoints') -Directory |
        Where-Object Name -Match '^\d+$' | Sort-Object Name -Descending | Select-Object -First 1
    $savedWeights = if ($savedCheckpoint) {
        Join-Path $savedCheckpoint.FullName 'pretrained_model/model.safetensors'
    } else { $null }
    if ($savedCheckpoint -and (Test-Path -LiteralPath $savedWeights -PathType Leaf)
            -and -not (Test-Path -LiteralPath $lastCheckpoint)) {
        New-Item -ItemType Junction -Path $lastCheckpoint -Target $savedCheckpoint.FullName | Out-Null
        Write-Warning 'Training weights saved; created a Windows junction for checkpoints/last.'
        exit 0
    }
    throw 'Pi0.5 training failed.'
}
