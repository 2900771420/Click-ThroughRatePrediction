param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('standard-final', 'decay3')]
    [string]$Variant
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$predictorPath = Join-Path $projectRoot 'src\models\predict_ftrl.py'

if ($Variant -eq 'standard-final') {
    $configPath = Join-Path $projectRoot 'configs\ftrl_cross_device_model_full.yaml'
    $checkpointPath = Join-Path $projectRoot 'models\ftrl_021_final\state.npz'
    $outputPath = Join-Path $projectRoot 'data\processed\submission_ftrl_standard_checkpoint.csv.gz'
    $metricsPath = Join-Path $projectRoot 'reports\experiments\ftrl_standard_checkpoint_prediction.json'
}
else {
    $configPath = Join-Path $projectRoot 'configs\ftrl_decay3_rolling_20141030.yaml'
    $checkpointPath = Join-Path $projectRoot 'models\ftrl_026_decay3_rolling_20141030\state.npz'
    $outputPath = Join-Path $projectRoot 'data\processed\submission_ftrl_decay3_checkpoint.csv.gz'
    $metricsPath = Join-Path $projectRoot 'reports\experiments\ftrl_decay3_checkpoint_prediction.json'
}

foreach ($requiredPath in @($pythonPath, $predictorPath, $configPath, $checkpointPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "必需文件不存在 $requiredPath"
    }
}

$predictionArguments = @(
    $predictorPath,
    '--config', $configPath,
    '--checkpoint', $checkpointPath,
    '--output', $outputPath,
    '--metrics', $metricsPath
)

Push-Location -LiteralPath $projectRoot
try {
    & $pythonPath @predictionArguments
    if ($LASTEXITCODE -ne 0) {
        throw "FTRL 测试预测失败 退出码 $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
