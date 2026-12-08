param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('benchmark', 'run', 'validate-submission')]
    [string]$Mode,

    [switch]$Resume,
    [switch]$AllowLongRun
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$trainerPath = Join-Path $projectRoot 'src\models\train_final_ftrl.py'
$configPath = Join-Path $projectRoot 'configs\ftrl_final_submission.yaml'

foreach ($requiredPath in @($pythonPath, $trainerPath, $configPath)) {
    if (-not (Test-Path -LiteralPath $requiredPath -PathType Leaf)) {
        throw "必需文件不存在 $requiredPath"
    }
}

if ($Mode -ne 'run' -and ($Resume -or $AllowLongRun)) {
    throw '只有 run 模式可以使用 Resume 或 AllowLongRun'
}
if ($Mode -eq 'run' -and -not $AllowLongRun) {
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
        throw "标准 FTRL 最终流程失败 退出码 $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
