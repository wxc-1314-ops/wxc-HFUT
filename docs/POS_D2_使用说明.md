# POS_D2 使用说明

## 1. 模块组成

| 目录/文件 | 作用 |
|---|---|
| `POS_45/POS_D2/` | 原始核心算法和其自带的可视化/实验脚本，不在平台侧修改 |
| `POS_D2_Panel/studio.py` | Windows Tkinter 可视化主程序 |
| `POS_D2_Panel/engine.py` | 视频/摄像头输入、面部跟踪、ROI 采样、时间轴适配和调用核心 Stream |
| `POS_D2_Panel/export_results.py` | 生成 `features.xlsx` 和曲线图 |
| `POS_D2_Panel/camera_select.py`、`CameraNames.cs` | Windows DirectShow 摄像头枚举和选择 |
| `POS_D2_Panel/wrist.py`、`PulseLink.cs` | PulseStudio-v5 手环桥接、窗口选择和同窗对比 |
| `POS_D2_Panel/local_paths.py` | 本地路径配置解析 |
| `POS_D2_Panel/launch.ps1`、`Start.cmd`、`Demo.cmd` | 环境发现、依赖检查和启动 |
| `POS_45/POS_D2/LICENSE` | 原始算法许可证，再分发时保留 |

## 2. 首次配置

1. 安装或准备带 Tcl/Tk 的 Python 3.11；
2. 复制根目录 `local_settings.example.json` 为 `local_settings.json`；
3. 填写自己的 `python`、`dataset_root`、`video`、`pulse_studio`、`output_dir`，所有字段均可留空；
4. 启动 `POS_D2_Panel\Start.cmd`。

已有的 `rppg_env` 环境无需重装；启动脚本会检查导入依赖并自动寻找解释器。路径配置细节见[环境配置说明](环境配置说明.md)。

## 3. 界面和按键

- **输入来源**：左上角选择「离线视频」或「电脑摄像头」；
- **选择视频**：选择任意目录下的视频文件；
- **旋转**：自动、0°、90°、180°、270°；
- **速度**：1×、2×、4×、最快（只影响离线视频播放节奏）；
- **开始检测**：开始分析；
- **暂停 / 继续**：空格键；
- **结束并保存**：Esc 键或按钮；
- **打开结果**：打开本次输出目录；
- 回车键在未运行时开始检测。

## 4. 离线视频流程

1. 选择「离线视频」，点击「选择视频」；
2. 选择旋转和速度；
3. 点击「开始检测」（或回车）；
4. 观察左侧 ROI 框、右侧 BVP 波形和下方 HR/PRV 指标；
5. 按空格暂停/继续，按 Esc 结束并保存；
6. 点击「打开结果」查看 Excel 和曲线图。

示例视频的默认路径可以是 `dataset_root/Fold4_part2/45/0.mp4`，也可以在 `local_settings.json` 中直接设置 `video`。找不到默认视频时会弹出选择窗口。离线视频使用全视频分析，不与本次实时手环对比。

## 5. 摄像头流程

1. 选择「电脑摄像头」，在 Windows 弹窗中允许访问；
2. 平台枚举彩色摄像头，优先前置/内置设备；
3. 按实际时间采样三 ROI RGB，按 12.5 Hz 对齐送入与离线相同的 Stream；
4. 实时显示波形和指标；Esc 结束保存；
5. 没有手环、没有 PulseStudio、没有数据集时仍可以单独使用摄像头；
6. 连接手环后可以进行同窗对比。

摄像头读取失败时先检查 Windows 隐私权限、摄像头是否被占用，以及 `CameraNames.cs` 是否在 `POS_D2_Panel` 目录中。

## 6. 指标与窗口

- **HR**：由 BVP 脉搏信号估计，单位 bpm；
- **AVNN**：平均脉搏间期，单位 ms；
- **SDNN**：脉搏间期标准差，单位 ms；
- **RMSSD**：相邻间期差值的均方根，单位 ms；
- **LF/HF**：LF/HF 功率比值（估计值，无单位）；
- 时域与频域指标需要足够长的连续有效信号；数据不足或质量不满足条件时留空；
- 详细窗口和数据质量规则以核心算法代码及原始 `POS_45/POS_D2/README.md` 为准。

这些指标来自摄像头 PPG/BVP 的估计，不是 ECG RR 间期的真值；不能用于医疗诊断。

## 7. 输出文件

默认输出在 `output_dir`（未配置时为 `POS_D2_Panel/results`）的时间戳目录：

- `features.xlsx`：
  - **检测概要**：本次检测的输入、帧数、有效样本、窗口和质量摘要；
  - **输入帧**：每帧时间、检测状态、BVP、指标、质量等；
  - **分块记录**：分析窗口截止时间、中心频率、权重、指标；
  - **逐搏间期**：逐搏时间、PPI、间期采用/剔除原因、峰位信息。
- 曲线图：`BVP.png`、`HR.png`、`AVNN.png`、`SDNN.png`、`RMSSD.png`、`LF_HF.png`（有有限值时生成）；
- 连接手环实时采集时额外生成 `comparison.xlsx`，字段见[手环连接说明](手环连接说明.md)。

## 8. 开发自检脚本

- `python -B test_wrist.py`：用默认视频模拟摄像头输入，注入 75 bpm 合成手环信号，验证手环接口、对比计算和 Excel 写入；不连接真实硬件；
- `python -B test_wrist.py --preview`：额外生成模拟界面截图（需要桌面会话）；
- `python -B verify.py`：用默认视频重新计算核心 BVP，并与 `POS_45/POS_D2/results/updates.csv`（原始参考输出，不在仓库中）及本地 `panel.npy` 比较。这是开发回归脚本，普通使用不需要运行。

这些脚本的输出位于 `output_dir`（或默认 `POS_D2_Panel/results`）下，已被 `.gitignore` 排除。

## 9. 跨电脑兼容注意点

- 不要写死磁盘和用户名；使用 `local_settings.json` 或 `POS_D2_*` 环境变量；
- 数据集和视频文件名可以不同，手动选择视频即可；
- PulseStudio-v5.exe 由各人本地提供，通过 `pulse_studio` 配置；
- 移动项目目录后，代码使用相对模块路径；外部路径仍由配置控制；
- 如果使用核心自带的 `run_visual.py`，它默认寻找示例视频，也可在命令行传入视频路径；其历史实验脚本/参考数据不在本仓库中。

## 10. 限制与研究声明

本项目不是医疗器械，不能用于诊断、治疗或健康决策。所有 HR/PRV 指标都是基于视频 PPG 或手环 PPG 的估计；当前没有 ECG 同步真值验证。手环数据还存在版本、协议和时钟同步方面的限制。实际精度和不同场景下的泛化能力需要进一步实验评估。
