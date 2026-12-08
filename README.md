# Avazu CTR FTRL 专版

这是一个独立、可直接运行的 Avazu CTR 预测项目，只保留以下两条模型链路：

- 标准 FTRL：最终预测权重为 `1.0`
- 三轮衰减 FTRL：学习率依次为 `0.1`、`0.085`、`0.07225`

这里的 `FTRL 1.0` 表示最终预测完全使用标准 FTRL，不表示 FTRL 参数 `alpha=1.0`。标准模型的 `alpha` 是 `0.1`。

项目不包含 LightGBM、DeepFM、模型融合、误差归因和算法选择过程文档。

## GitHub 版本说明

Git 仓库只保存代码、配置、测试和小型指标文件，不提交以下本地产物：

- `data/` 中的 Avazu 原始数据、验证预测和提交文件
- `models/` 中的模型检查点和恢复状态
- `.venv/` 等本地运行环境
- Kaggle 凭据和其他访问令牌

克隆仓库后，先按照 [DATA_SETUP.md](DATA_SETUP.md) 准备原始数据。模型、验证预测和提交文件均可由仓库中的脚本重新生成。

## 项目结构

```text
configs/               标准 FTRL 三轮衰减 FTRL 和时间切分配置
data/raw/              本地 Avazu 原始数据 Git 不跟踪
data/processed/        本地验证预测和提交文件 Git 不跟踪
models/                本地模型检查点和恢复状态 Git 不跟踪
reports/experiments/   训练 基准 验证和预测指标
scripts/               环境 检查 训练和预测入口
src/                   数据流 特征哈希 FTRL 和最终预测实现
tests/                 FTRL 及其数据链路测试
```

## 环境准备

在项目根目录运行：

```powershell
.\scripts\setup.ps1
```

脚本会创建 `.venv` 并安装本项目所需依赖。

## 检查现有项目文件

```powershell
.\.venv\Scripts\python.exe 'scripts\verify_project.py'
```

检查内容包括原始数据、标准模型、衰减模型、验证预测和标准提交文件是否存在，以及预测概率和提交行数是否合法。

该命令用于检查已经完整运行过训练与预测的本地项目。刚克隆的仓库尚未生成模型和预测文件时，应先运行后续训练与预测脚本。

## 标准 FTRL 滚动训练和验证预测

先对指定验证日执行基准估时：

```powershell
.\scripts\run_standard_validation.ps1 -ValidationDate 20141027 -Mode benchmark
```

训练并生成验证预测：

```powershell
.\scripts\run_standard_validation.ps1 -ValidationDate 20141027 -Mode train -AllowLongRun
```

`ValidationDate` 支持 `20141027`、`20141028`、`20141029`、`20141030`。

中断后恢复：

```powershell
.\scripts\run_standard_validation.ps1 -ValidationDate 20141027 -Mode train -AllowLongRun -Resume
```

## 三轮衰减 FTRL 训练和验证预测

三轮衰减从同一验证日的标准 FTRL 检查点开始。第一轮已经由标准模型完成，脚本继续执行第二轮和第三轮。

先执行基准估时：

```powershell
.\scripts\run_decay3_validation.ps1 -ValidationDate 20141027 -Mode benchmark
```

训练并生成验证预测：

```powershell
.\scripts\run_decay3_validation.ps1 -ValidationDate 20141027 -Mode train -AllowLongRun
```

中断后恢复：

```powershell
.\scripts\run_decay3_validation.ps1 -ValidationDate 20141027 -Mode train -AllowLongRun -Resume
```

## 标准 FTRL 最终测试集预测

最终流程使用截至 2014-10-30 的训练数据更新标准模型，并生成 Kaggle 提交文件。

先执行基准估时：

```powershell
.\scripts\run_standard_final.ps1 -Mode benchmark
```

执行最终训练和测试集预测：

```powershell
.\scripts\run_standard_final.ps1 -Mode run -AllowLongRun
```

只校验现有提交文件：

```powershell
.\scripts\run_standard_final.ps1 -Mode validate-submission
```

最终提交文件：

```text
data\processed\submission_ftrl_021.csv.gz
```

## 从现有检查点重新生成测试预测

标准最终检查点：

```powershell
.\scripts\run_checkpoint_prediction.ps1 -Variant standard-final
```

2014-10-30 三轮衰减滚动检查点：

```powershell
.\scripts\run_checkpoint_prediction.ps1 -Variant decay3
```

三轮衰减检查点的训练窗口截止到 2014-10-29，2014-10-30 是它的验证日。该命令提供完整的检查点预测链路，不把它标记为使用全部训练日期的最终模型。

项目中已经保存两条检查点预测链路的实际输出：

```text
data\processed\submission_ftrl_standard_checkpoint.csv.gz
data\processed\submission_ftrl_decay3_checkpoint.csv.gz
```

## 提交到 Kaggle

校验通过后，可以提交现有标准 FTRL 文件：

```powershell
.\.venv\Scripts\kaggle.exe competitions submit avazu-ctr-prediction `
    -f 'data\processed\submission_ftrl_021.csv.gz' `
    -m 'FTRL standard final' `
    --wait 600
```

## 运行测试

```powershell
.\scripts\run_tests.ps1
```

## 长训练保护

`benchmark` 只估算耗时，不启动完整训练。正式训练必须显式提供 `-AllowLongRun`，用于确认已经安排好训练时段。

## 数据边界

训练和验证按时间顺序切分，不随机打乱未来数据到训练集。预测文件保存样本 ID、标签、时间和概率，便于重复计算指标和检查样本对齐。
