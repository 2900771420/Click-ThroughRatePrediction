# Avazu 数据准备

Git 仓库不包含竞赛原始数据、模型检查点、验证预测或提交文件。

## 1. 安装环境

在项目根目录运行：

```powershell
.\scripts\setup.ps1
```

## 2. 配置 Kaggle API

在 Kaggle 账户设置中创建 API Token，并按照 Kaggle CLI 的要求保存凭据。不要把 `kaggle.json` 或 Token 提交到仓库。

首次下载前，需要在 Kaggle 网页中接受 Avazu 竞赛规则。

## 3. 下载并解压数据

```powershell
New-Item -ItemType Directory -Path 'data\raw' -Force
.\.venv\Scripts\kaggle.exe competitions download `
    -c avazu-ctr-prediction `
    -p 'data\raw'
Expand-Archive `
    -LiteralPath 'data\raw\avazu-ctr-prediction.zip' `
    -DestinationPath 'data\raw' `
    -Force
```

完成后应存在：

```text
data\raw\train.gz
data\raw\test.gz
data\raw\sampleSubmission.gz
```

## 4. 生成模型和预测

先运行标准 FTRL 滚动训练，再运行对应日期的三轮衰减训练。完整命令见 [README.md](README.md)。

正式训练入口要求显式提供 `-AllowLongRun`，避免误启动长时间训练。
