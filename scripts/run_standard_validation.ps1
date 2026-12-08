param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('20141027', '20141028', '20141029', '20141030')]
    [string]$ValidationDate,

    [Parameter(Mandatory = $true)]
    [ValidateSet('benchmark', 'train')]
    [string]$Mode,

    [switch]$Resume,
    [switch]$AllowLongRun
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$trainerPath = Join-Path $projectRoot 'src\models\train_ftrl.py'

$configName = if ($ValidationDate -eq '20141030') {
    'ftrl_cross_device_model_full.yaml'
} else {
    "ftrl_rolling_validate_$ValidationDate.yaml"
}
$configPath = Join-Path $projectRoot "configs\$configName"

foreach ($requiredPath in @($pythonPath, $trainerPath, $configPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "必需文件不存在 $requiredPath"
    }
}

if ($Mode -eq 'benchmark' -and ($Resume -or $AllowLongRun)) {
    throw 'benchmark 模式不能使用 Resume 或 AllowLongRun'
}
if ($Mode -eq 'train' -and -not $AllowLongRun) {
    throw '正式训练必须显式提供 -AllowLongRun'
}

$trainingArguments = @($trainerPath, '--config', $configPath, '--mode', $Mode)
if ($Resume) {
    $trainingArguments += '--resume'
}
if ($AllowLongRun) {
    $trainingArguments += '--allow-long-run'
}

Push-Location -LiteralPath $projectRoot
try {
    & $pythonPath @trainingArguments
    if ($LASTEXITCODE -ne 0) {
        throw "标准 FTRL 执行失败 退出码 $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
