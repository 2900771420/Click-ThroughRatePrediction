$ErrorActionPreference = 'Stop'

$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw "Python 解释器不存在 $pythonPath"
}

Push-Location -LiteralPath $projectRoot
try {
    & $pythonPath -m pytest -q
    if ($LASTEXITCODE -ne 0) {
        throw "测试失败 退出码 $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}
