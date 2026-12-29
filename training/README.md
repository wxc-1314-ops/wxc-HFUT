# LSTM-MHA 训练目录（FacePhys_Panel 十维模型）

按硕士论文《基于视频面部特征和生理特征的非接触式疲劳检测》的训练思路实现：

- 标签：训练时 `0`(Alert) → 非疲劳 `0`，`10`(Drowsy) → 疲劳 `1`，排除 `5`(Low Vigilant) 以降低视频级标签噪声；阈值校准与最终评估仍按 `0/5` 非疲劳、`10` 疲劳
- 样本：300 帧不重叠窗口（`window_stride=300`），标签继承视频；窗口内逐通道 Min-Max 归一化
- 缺失值：`config.json` 的 `missing_values` 为 `bounded_interp` 轻微放宽模式——
  行为五维（EAR/MAR/PERCLOS/Pitch/Roll）必须完整；生理五维（HR/AVNN/SDNN/RMSSD/LF/HF）
  允许在连续人脸片段内部对不超过 `max_gap_seconds=15` 秒的短缺口沿用上一有效值（ffill），
  且整窗原始缺失比例不超过 35%、单通道缺失比例不超过 50%、不做外推、不跨人脸片段。
  将 `mode` 改为 `strict` 即可回到平台原先的“十维全有限”严格规则。
- 划分：按受试者划分 train/val/test，同一受试者的所有视频只进入一个划分
- 模型：直接复用 `FacePhys_Panel/lstm_mha_ten.py` 的 `FatigueDetectionModel`
  （单层 LSTM 64 → 4 头多头自注意力 → Dropout 0.3 → FC 64→32→1）
- 训练：`BCEWithLogitsLoss` + `Adam(lr=0.001)`，`batch_size=32`，最多 80 epochs，按验证集 loss 早停（耐心 15 轮），阈值固定 0.5
- 校准：`calibrate.py` 在验证集上按 F1 选最佳工作点，把 logit 偏置并入最后一层 FC 的 bias，使平台 0.5 阈值直接可用
- 评估：Accuracy / Precision / Recall / F1 / AUC，并可与平台 `Predictor` 做一致性校验

> 说明：论文超参数实验里 LSTM 隐藏层 128 单元最优；当前平台 `FacePhys_Panel/fatigue.py`
> 推理端固定按 `FatigueDetectionModel(10)` 即 64 单元实例化，为保证权重能直接加载，本目录训练 64 单元。

## 环境

使用已配置好的 rppg_env：

```powershell
$PY = "C:\疲劳监测\rppg_环境\rppg_env\python.exe"
$ROOT = "C:\Users\think\Doubao\chats\2026-12-26\new-chat-1\wxc-HFUT-rppg-behavior-events"
cd $ROOT
```

## 1. 单视频试跑

```powershell
& $PY -B -X utf8 training\extract_features.py `
  --video "E:\UTA-RLDD\Fold1_part1\01\0.mov" `
  --out training\extracted_features --window-stride 300
```

提取完成后看 `training\extracted_features\index.csv` 的 `complete_rows`、`valid_windows`
以及十维各通道有效率。

## 2. 分批次提取全部视频（182 个视频）

`config.json` 已设置 `dataset_root = E:/UTA-RLDD`、`extract_dir = training/extracted_features`、
`window_stride = 300`。按每批 20 个视频处理：

```powershell
for ($i = 1; $i -le 10; $i++) {
  & $PY -B -X utf8 training\extract_features.py --config training\config.json --batch-size 20 --batch-index $i
}
```

- 每批结束都会刷新 `training\extracted_features\index.csv`
- 已完成的视频自动跳过，可断点续跑
- 也可以只跑某一批：`--batch-size 20 --batch-index 3`
- 失败视频记录在 `training\extracted_features\errors.csv`，不会中断整批
- 当前平台（Seq-rPPG）对 HRV 质量要求较严，部分视频可能只有很少或 0 个 300 帧完整窗口；
  提取结果保存的是逐帧完整序列，修改 `frames`/`window_stride` 后无需重新提取视频，只需重新训练

## 3. 分批次训练

```powershell
& $PY -B -X utf8 training\train.py --config training\config.json `
  --out training\runs\ten_64_mha
```

- 每个 epoch 用 `DataLoader` 按 `batch_size=32` 小批量训练，并每 10 个 batch 打印一次进度；
  可用 `--batch-size`、`--accum-steps` 调整显存/内存占用
- 每个 epoch 自动保存 `checkpoint_last.pt`；中断后继续：

```powershell
& $PY -B -X utf8 training\train.py --config training\config.json `
  --out training\runs\ten_64_mha --resume auto
```

- 若先训练完一批数据、拿到新特征后再继续训练，可从已有权重初始化：

```powershell
& $PY -B -X utf8 training\train.py --config training\config.json `
  --out training\runs\ten_64_mha_stage2 --init-weights training\runs\ten_64_mha\lstm_mha_ten.pt
```

输出目录包含：

- `lstm_mha_ten.pt`：最佳验证指标对应的纯 `state_dict`
- `fatigue_model.json`：平台识别用的模型配置
- `training_config.json`、`training_metrics.json`、`checkpoint_last.pt`

## 4. 阈值校准、评估与平台一致性检查

```powershell
& $PY -B -X utf8 training\calibrate.py --config training\config.json `
  --run-dir training\runs\ten64_300_no5 `
  --out training\runs\ten64_300_no5_calibrated

& $PY -B -X utf8 training\evaluate.py --config training\config.json `
  --model-dir training\runs\ten64_300_no5_calibrated --split test --platform-check
```

`platform_check.max_abs_diff` 应小于 1e-5，表示训练端与 `FacePhys_Panel/fatigue.py` 的
`Predictor` 推理结果一致。

## 5. 接入 FacePhys_Panel

把训练输出目录里的两个文件复制到 `FacePhys_Panel\`：

```powershell
copy training\runs\ten_64_mha\lstm_mha_ten.pt FacePhys_Panel\
copy training\runs\ten_64_mha\fatigue_model.json FacePhys_Panel\
```

`FacePhys_Panel\fatigue.py` 要求 `frames=300`、`window_minmax`、`positive="疲劳"`，
并且十维列顺序与 `NAMES` 完全一致。平台 `Fusion` 默认窗口长度也已改为 300 帧，并在加载模型后按 `fatigue_model.json` 的 `frames` 自动同步。

## 文件说明

| 文件 | 作用 |
|---|---|
| `config.json` | 当前训练配置（数据集 E:/UTA-RLDD、训练 0 vs 10 排除 state 5、300 帧步长 300） |
| `dataset.py` | 十维常量、完整块/窗口切分、窗口归一化、按受试者划分、指标、平台模型类导入 |
| `extract_features.py` | 调用 `FacePhys_Panel` 平台算法逐帧提取十维特征，支持分批次、断点续传、异常记录 |
| `train.py` | 小批量训练 LSTM-MHA，支持梯度累积、早停、checkpoint 续训、权重初始化增量训练 |
| `calibrate.py` | 按验证集 F1 校准最后一层 bias，输出可直接部署的权重和模型配置 |
| `evaluate.py` | 评估指标 + 平台 Predictor 一致性检查 |

## 当前分支部署模型

本分支包含可直接运行的完整训练后算法：

- 平台入口：`FacePhys_Panel/Start.cmd` 或 `FacePhys_Panel/launch.ps1`
- 推理代码：`FacePhys_Panel/fatigue.py`、`FacePhys_Panel/lstm_mha_ten.py`
- 部署权重：`FacePhys_Panel/lstm_mha_ten.pt`
- 模型配置：`FacePhys_Panel/fatigue_model.json`（300 帧、十维特征、window_minmax 归一化）
- 完整训练产物：`training/runs/ten64_300_no5_sqi04_conservative/`
- 训练与评估脚本：`training/train.py`、`calibrate.py`、`evaluate.py`、`extract_features.py` 等

原始视频、逐帧特征 `.npz`、导出结果和运行日志因为体积与隐私原因不提交到仓库，需按上文从 `E:/UTA-RLDD` 重新提取生成。