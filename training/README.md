# training 目录说明（LSTM-MHA 模型训练交接）

本目录是给队友后续训练 **原始 64 单元 LSTM-MHA 十维疲劳二分类模型** 的独立入口。平台
`POS_D2_Panel12.23/` 与训练代码相互独立：平台启动时不会执行本目录的任何训练、交叉验证或绘图代码。

> 当前仓库 **不包含任何训练完成的 `.pt` 权重**。`POS_D2_Panel12.23/` 中也没有 `fatigue_model.json`，
> 平台未加载权重时会显示“待提供 64 单元权重及训练字段顺序”，此时仍可完成视频特征提取、可视化与结果导出。

## 1. 文件说明

| 文件 | 作用 |
|---|---|
| `dataset.py` | 数据与标签解析工具；十维字段常量；900 帧完整窗口构建（与平台 `fatigue.py` 同一个规则）；按受试者划分；per-window MinMax；Accuracy/Precision/Recall/F1/AUC 指标；导入平台同一个模型类 |
| `extract_features.py` | **批量/单视频特征提取**：调用 `POS_D2_Panel12.23/engine.py`、`behavior.py`、`fatigue.py` 以及 `POS_45/POS_D2`，逐帧生成十维特征；支持断点续传、跳过已完成、记录异常、覆盖率统计、Excel 导出 |
| `train.py` | 按受试者划分 train/val/test 训练 64 单元 4 头 LSTM-MHA；保存最佳权重、`fatigue_model.json`、配置与指标 |
| `evaluate.py` | 在验证/测试划分上评估 Accuracy、Precision、Recall、F1、AUC；`--platform-check` 校验训练端与平台 `Predictor` 推理完全一致 |
| `config.example.json` | 配置模板；复制为 `training/config.json` 后修改（`config.json` 和权重、提取结果均被 `.gitignore` 忽略） |
| `legacy_lstm_mha_ten_reference.py` | 原始 `lstm-mha-ten.py` 历史参考版（仅保留来源与思路，**不在平台启动或训练中使用**；原脚本的 `int(file[0])` 标签规则和逐窗随机划分有缺陷，不要照搬） |

## 2. 快速命令（PowerShell，在仓库根目录执行）

```powershell
# 选择已有 rppg_env（队友路径不同时改成自己的 python.exe）
$PY = "D:\Project\rppg_env\rppg_env\python.exe"

# 看到当前分支和仓库位置
git status
$PWD
```

### 2.1 单视频提取（先确认流程）

```powershell
& $PY -B -X utf8 training\extract_features.py `
  --video "D:\ResearchData\UTA-RLDD\Fold4_part2\45\0.mp4" `
  --out training\extracted_features --window-stride 25 --xlsx
```

- 单视频模式若路径/文件名不能推断受试者和 0/5/10，可加 `--subject-id 45 --state-label 0`。
- 输出在 `training/extracted_features/videos/`：`.npz`（`features`、`time_s`、`d2_end_s`、`segment_id`、`behavior`）、`.json`（元数据）、可选 `.xlsx`；以及 `index.csv`。
- `--xlsx` 会生成 `十维特征`（十维字段）和 `行为辅助（非模型输入）` 工作表；批量默认不写 Excel 以节省时间。
- 平台界面“结束并保存”也会生成 `fatigue.xlsx`（逐帧十维输入、模型判定、腕表联动、配置），可用于单次人工查看。

### 2.2 批量提取整个数据集

```powershell
copy training\config.example.json training\config.json
notepad training\config.json     # 修改 dataset_root（UTA-RLDD 根目录）和 extract_dir（输出目录）
& $PY -B -X utf8 training\extract_features.py --config training\config.json
```

- 目录递归读取：`FoldX_partY/<受试者>/<状态>.<mp4|mov|avi|mkv|m4v|webm>`；支持 `0/5/10` 以及 `10_1`、`10_2` 等数字后缀拆分片段。
- 每个视频独立初始化 Behavior / D2 Stream / Fusion；标签只写入 `metadata` 和 `index.csv`，**不在 `features` 数组内**。
- 断点续传：已完成的 `.npz+.json` 默认跳过；`--force` 重跑；失败视频写入 `errors.csv` 并继续下一个；`--max-videos N` 可先小批量试跑。
- `index.csv` 字段包含 subject_id、state_label、fps、complete_rows、complete_row_fraction、valid_windows 以及十维各通道有效率。
- **关键提醒**：平台 Fusion 要求十维全部有限、同一人脸片段、帧间隔 ≤0.6 s 才组成连续窗口；任何一项缺失都会清空窗口。LF/HF 最早约在视频 90 s 后才出现且部分时段缺失，因此很多视频可能只有很少甚至 0 个有效 900 帧窗口。单视频抽样实测见 `docs/12.23/十维特征数据说明.md`。批量提取后请先检查 `index.csv`，不要用填零/无限保持旧值掩盖缺失。

### 2.3 训练

```powershell
& $PY -B -X utf8 training\train.py --config training\config.json --out training\runs\ten_64_mha
```

- 默认读取 `training/config.json`；可用 `--data-dir` 覆盖提取目录；`--epochs`、`--batch-size`、`--lr`、`--seed`、`--device`、`--selection` 可临时覆盖配置。
- 网络结构固定为原版：`input_dim=10, lstm_units=64, attention_heads=4, dropout_rate=0.3`，单向 LSTM → 4 头自注意力 → 最后时间步 → FC 64→32 → ReLU → Dropout(0.3) → FC 32→1。`train.py` 直接 `from lstm_mha_ten import FatigueDetectionModel`（导入自 `POS_D2_Panel12.23/`），不允许改结构与平台不一致。
- 损失 `BCEWithLogitsLoss`（不在模型内部重复 sigmoid），推理/评估时对原始 logit 只做一次 `sigmoid`；平台分类阈值固定 0.5（`score > 0.5` 判疲劳）。
- 训练集/验证集/测试集严格按受试者划分（`split.seed` 决定），同一受试者不同视频或相邻重叠窗口不会分散到不同划分。
- 标签策略在 `labels` 显式配置：默认 `non_fatigue_states=[0,5]`、`fatigue_states=[10]`。若要**排除 5 级**做对照：把 `exclude_states` 改为 `[5]`，`non_fatigue_states` 改为 `[0]`。标签来自元数据 `state_label`，不再使用文件名第一个字符。
- 输出目录包含：`lstm_mha_ten.pt`（最佳验证指标对应的纯 `state_dict`）、`fatigue_model.json`、`training_config.json`、`training_metrics.json`。

### 2.4 评估与平台一致性检查

```powershell
& $PY -B -X utf8 training\evaluate.py --config training\config.json `
  --model-dir training\runs\ten_64_mha --split test --platform-check
```

- 输出 Accuracy/Precision/Recall/F1/AUC、混淆矩阵、窗口数，并写 `evaluation_metrics.json`。
- `--platform-check` 会把权重与 `fatigue_model.json` 放进临时目录，导入 `POS_D2_Panel12.23/fatigue.py` 的 `Predictor`，对同一批原始窗口比较平台分数与训练端分数；`max_abs_diff` 应接近 0（测试容差 1e-5）。

### 2.5 接入平台

把训练输出目录里的 `lstm_mha_ten.pt` 与 `fatigue_model.json` 复制到 `POS_D2_Panel12.23/`：

```powershell
copy training\runs\ten_64_mha\lstm_mha_ten.pt POS_D2_Panel12.23\
copy training\runs\ten_64_mha\fatigue_model.json POS_D2_Panel12.23\
```

平台 `fatigue.Predictor` 要求 `fatigue_model.json` 的 `columns / frames / positive / normalization` 与训练一致（`frames=900`、`window_minmax`、`positive="疲劳"`）。真实权重、`fatigue_model.json` 和提取结果都不应提交到 GitHub（见根 `.gitignore`）。

## 3. 配置模板字段（config.example.json）

| 字段 | 说明 |
|---|---|
| `dataset_root` | UTA-RLDD 根目录（含 `FoldX_partY/受试者/状态视频`），相对路径按仓库根解析 |
| `extract_dir` | 特征提取输出目录，默认 `training/extracted_features`（已忽略） |
| `frames` | 模型窗口帧数，默认 900（平台支持 1–4096，但交接与文档按 900） |
| `window_stride` | 训练窗口滑动步长（帧）。900=不重叠；25 约等于平台在 12.5 fps 源视频上每 2 秒刷新一次窗口；建议按数据源帧率选择并在文档/元数据中记录 |
| `rotation` | 特征提取旋转：`auto` 或 `0/90/180/270` |
| `labels` | `non_fatigue_states` / `fatigue_states` / `exclude_states`，显式定义 0/5/10 的用法 |
| `split` | `seed`、`train/val/test` 比例（按受试者） |
| `model` | 必须保持 10/64/4/16/0.3/单向；与平台不一致时 `train.py` 直接报错 |
| `training` | `epochs`、`batch_size`、`learning_rate`、`threshold=0.5`、`seed`、`device`、`selection`（`val_auc`/`val_loss`/`val_accuracy`） |

## 4. 抽取数组与元数据格式

`<extract_dir>/videos/<video_id>.npz` 键：

- `features`: `(frames, 10)` float32，顺序严格为 `EAR, MAR, PERCLOS, Pitch, Roll, HR, AVNN, SDNN, RMSSD, LF/HF`；缺失为 `NaN`；
- `time_s`: `(frames,)` 源视频帧时间（秒，来自平台 engine 时间戳）；
- `d2_end_s`: `(frames,)` 该帧使用的最近已提交 D2 生理块截止时间（秒）；无块为 `NaN`；
- `segment_id`: `(frames,)` 连续人脸片段编号（平台 session.frames 第二列）；0 表示当前无活动片段；
- `behavior`: `(frames, 12)` 行为辅助通道（`Time_s, EAR, MAR, Pitch, Yaw, Roll, LeftEAR, RightEAR, CalibrationValid, Threshold, Closed, PERCLOS_pct`），**不作为模型输入**。

`videos/<video_id>.json` 保存：`subject_id`、`state_label`、`clip`、`fold`、`source_rel`、`fps`、`n_frames`、行为标定信息（`locked/ear_p70/threshold/valid_seconds`）、十维字段与各通道有效率、完整块区间、有效窗口数、`extraction_version`（平台+算法源码 LF 规范化 SHA-256）等。

## 5. 设计约束与已知限制

- 每个源视频帧一行（不重采样到 15 Hz）；900 帧在不同源帧率下是不同秒数（12.5 fps=72 s、15 fps=60 s、30 fps=30 s）。平台/本训练不使用 framework_B 的 15 Hz 特征或 30 时间步网络。
- P70 标定：前 30 s 内至少 20 s 有效样本，使用有效 EAR 第 70 百分位×0.60 固定阈值，标定完成后回算前 30 s 的 PERCLOS；`PERCLOS` 使用最近最多 30 个有效帧。标定失败（如人脸缺失/光照差）时行为相关通道仍可能为空，整段无法形成完整窗口。
- 特征提取复用平台算法，CPU 较慢（实测 1080p≈7350 帧约 60–80 s/视频，视机器而定）；全量 182 个视频可能需数小时，请用断点续传并先小批量验证。
- 原始 `legacy_lstm_mha_ten_reference.py` 仅作参考，依赖 pandas/scikit-learn/seaborn 且划分方式有数据泄漏，不可作为正式训练入口。
