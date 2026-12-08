# 项目内容清单

## 保留的模型

- 标准 FTRL 四日滚动模型和验证预测
- 截至 2014-10-30 的标准 FTRL 最终模型和测试提交
- 三轮衰减 FTRL 四日滚动模型和验证预测
- 2014-10-30 三轮衰减滚动检查点的测试预测

## 保留的数据

- `data\raw\train.gz`
- `data\raw\test.gz`
- `data\raw\sampleSubmission.gz`
- 四份标准 FTRL 滚动验证预测
- 四份三轮衰减 FTRL 滚动验证预测
- 三份 4,577,464 行测试预测文件

八份滚动验证预测合计 33,127,556 行。

## 训练和预测入口

- `scripts\run_standard_validation.ps1`
- `scripts\run_decay3_validation.ps1`
- `scripts\run_standard_final.ps1`
- `scripts\run_checkpoint_prediction.ps1`

所有正式训练入口都要求显式提供 `-AllowLongRun`。基准模式只估时，不启动完整训练。

## 实际检查结果

- 精简项目测试：45 项通过
- 原始数据、九个模型检查点和八份滚动预测检查通过
- 标准最终提交：4,577,464 行
- 标准检查点重算提交：4,577,464 行
- 三轮衰减检查点提交：4,577,464 行

## 三轮衰减检查点边界

`ftrl_026_decay3_rolling_20141030` 使用截至 2014-10-29 的训练窗口执行三轮学习，2014-10-30 是验证日。其测试预测用于保留完整预测链路，不标记为使用截至 2014-10-30 全部标签训练的最终模型。
