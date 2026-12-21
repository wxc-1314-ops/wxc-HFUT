# 基于视频面部特征和生理特征的非接触式疲劳检测系统

## 当前分支 · B 版 LSTM-MHA

请先看 **[B 版运行说明](framework_B/README.md)**。配置好 Python 3.11 环境后，在 Windows 下运行 `framework_B\启动B版.cmd`，选择自己的视频。默认使用独立测试版，另外保留点积实验版、论文校正版和全量复训版。四套模型均为研究用途。

B 版位于 `framework_B/`，与下方旧集成版分开。B 版包含精简推理权重，原始视频、特征缓存、受试者名单和本机输出均不随仓库提供。

## 原集成版与基础面板

> 团队协作仓库：<https://github.com/wxc-1314-ops/wxc-HFUT>
>
> **挑战杯集成版 · feature/challenge6-integration**
>
> [操作与复现](使用说明.md) · [试验结果和限制](试验结果.md) · [项目复盘视频（3 分 05 秒）](docs/项目复盘.mp4) · [中文字幕](docs/项目复盘.srt)

`challenge/` 在保留原 POS_D2 面板的基础上，集成单目视频行为与生理特征、LSTM 和四头注意力、离线回放、腕表对照及表格导出。下文介绍原 POS_D2 模块。新研究台的入口是 `python challenge/app.py`，环境和数据准备见[使用说明](使用说明.md)。

**仅供研究。** 旧集成版不含原片、样例缓存或模型权重。无权重时可提取特征并导出。首轮融合模型把 65 个测试窗口全部判为疲劳，分类效果未达标。腕表对照仅做过模拟验证，研究台不发送刺激指令。

## 1. 项目背景与研究目标

本项目是大学生创新创业训练项目。研究目标是利用普通摄像头采集面部视频，在面部 ROI 上提取非接触式 rPPG 信号，估计脉搏波形及 HR/PRV 指标，并通过可视化平台与手环 PPG 进行同时间窗口对比，为后续的疲劳特征分析和模型研究提供可复现的数据处理、实验记录与工程基础。

本项目仅用于算法研究和教学实验，不是医疗器械，不用于诊断或健康决策。

## 2. POS_D2 算法简介

POS_D2 核心算法位于 `POS_45/POS_D2/`，基于 POS（Plane-Orthogonal-to-Skin）投影思路和多区域 rPPG 处理，主要流程包括：

- 对额头、左侧脸颊、右侧脸颊三个 ROI 获取 RGB 时序；
- 在固定时间轴上执行 POS 投影、稀疏去趋势和带通滤波，得到区域 BVP；
- 通过候选频率评分、历史约束和区域权重平滑进行多区域信号融合；
- 计算 HR、AVNN、SDNN、RMSSD、LF/HF 等估计指标（定义见第 17 节）；
- 由 `POS_D2_Panel` 负责视频/摄像头输入、面部跟踪、实时可视化和 Excel 导出。

POS_D2 的原始算法文件保持不动。平台只通过导入和输入适配使用它们，不在平台侧修改滤波参数、峰值检测、融合权重或指标公式。算法的详细说明、实验记录和许可证见 `POS_45/POS_D2/README.md` 与 `POS_45/POS_D2/LICENSE`。

## 3. 系统功能

1. POS_D2 非接触式脉搏信号提取；
2. 面部额头、左右脸颊三 ROI 检测；
3. 多区域 BVP 信号融合；
4. HR、AVNN、SDNN、RMSSD、LF/HF 指标计算；
5. 离线视频检测；
6. 电脑摄像头实时检测；
7. 生理指标实时可视化；
8. PulseStudio-v5 手环接口（PulseLink 桥接 + `wrist.py`）；
9. 摄像头与手环同时间窗口生理指标对比；
10. `features.xlsx`、`comparison.xlsx` 及曲线图导出。

摄像头与手环 PPG 得到的都是基于脉搏信号的估计值，不等同于 ECG 的 RR 间期或医学级 HRV 真值。

## 4. 系统架构

```mermaid
flowchart LR
    A["离线视频 / 电脑摄像头"] --> B["人脸检测与三区域 ROI"]
    B --> C["区域 RGB 时序"]
    C --> D["POS_D2 核心算法<br/>POS 投影 / 滤波 / 融合"]
    D --> E["BVP 与 HR / PRV 指标"]
    E --> F["POS_D2_Panel 可视化平台"]
    W["PulseStudio-v5 手环程序<br/>本地配置，不随仓库分发"] --> G["PulseLink.cs / wrist.py"]
    G --> H["手环 PPG 与 PRV 估计"]
    F --> I["comparison.xlsx 同窗对比"]
    H --> I
    F --> J["features.xlsx + 曲线图"]
    K["local_settings.json / 环境变量"] -. 路径配置 .-> B
    K -. 路径配置 .-> F
    K -. 路径配置 .-> W
```

## 5. 项目目录结构

```text
wxc-HFUT/
├── POS_45/
│   └── POS_D2/
│       ├── d2.py
│       ├── beats.py
│       ├── prv.py
│       ├── video.py
│       ├── dashboard.py
│       ├── report.py
│       ├── run_visual.py
│       ├── test_stream.py
│       ├── unsupervised_methods/
│       │   ├── __init__.py
│       │   └── utils.py
│       ├── LICENSE
│       ├── README.md
│       └── requirements.txt
├── POS_D2_Panel/
│   ├── studio.py
│   ├── engine.py
│   ├── export_results.py
│   ├── camera_select.py
│   ├── CameraNames.cs
│   ├── wrist.py
│   ├── PulseLink.cs
│   ├── local_paths.py
│   ├── launch.ps1
│   ├── Start.cmd
│   ├── Demo.cmd
│   ├── requirements.txt
│   ├── test_wrist.py
│   ├── verify.py
│   └── README.md
├── docs/
│   ├── POS_D2_使用说明.md
│   ├── 手环连接说明.md
│   └── 环境配置说明.md
├── local_settings.example.json
├── CONTRIBUTING.md
├── .gitignore
└── README.md
```

如果团队后续把生理信号模块放在独立子目录中，只要保持 `POS_D2_Panel/` 与 `POS_45/POS_D2/` 的相对位置，并相应设置配置文件位置，代码中的相对导入关系仍然有效。

## 6. Python 环境要求

- 操作系统：Windows 10/11（平台界面基于 Tkinter，摄像头枚举和 PulseLink 桥接依赖 Windows）；
- Python：建议 3.11，安装时保留 Tcl/Tk；
- 已有 `rppg_env` 的成员可以直接使用现有环境，不需要重新安装依赖；
- 新建环境时安装 `POS_D2_Panel/requirements.txt`：
  - numpy 1.26.4
  - scipy 1.13.1
  - opencv-contrib-python 4.11.0.86
  - openpyxl 3.1.5
  - matplotlib 3.9.2
  - Pillow 13.0.0
- `tkinter` 是 Python 自带模块，但必须使用带 Tcl/Tk 的 Python；
- PulseLink 桥接需要 Windows PowerShell 和 .NET Framework 4.x（包含 `csc.exe` 与 WPF 程序集）；
- 可选：VS Code 或 PyCharm。

`requirements.txt` 只列出本项目实际用到的第三方库，不包含 `rppg_env` 中的其余实验依赖，也不能用整个环境的 `pip freeze` 代替。

## 7. 从 GitHub 克隆项目

```powershell
git clone --branch feature/challenge6-integration https://github.com/wxc-1314-ops/wxc-HFUT.git
cd wxc-HFUT
```

原版生理信号面板仍在 `POS_D2_Panel/`。如果只需查看原分支，可访问 [feature/pos-d2-physiology](https://github.com/wxc-1314-ops/wxc-HFUT/tree/feature/pos-d2-physiology)。

## 8. 已有 rppg_env 环境的配置方法

复制配置模板：

```powershell
Copy-Item local_settings.example.json local_settings.json
```

编辑 `local_settings.json`，把 `python` 指向自己的解释器，例如：

```json
{
    "python": "D:/Python/rppg_env/python.exe",
    "dataset_root": "F:/实验视频/UTA-RLDD",
    "video": "",
    "pulse_studio": "",
    "output_dir": ""
}
```

然后可以直接双击 `POS_D2_Panel\Start.cmd`。启动脚本会检查依赖并自动寻找可用的 Python；环境位置特殊的电脑请使用 `local_settings.json` 或 `POS_D2_PYTHON`。也可以直接激活环境后运行：

```powershell
cd POS_D2_Panel
python -B studio.py
```

`local_settings.json` 已被 `.gitignore` 忽略，不会提交，也不会被 `git pull` 覆盖。完整配置字段见[环境配置说明](docs/环境配置说明.md)。

## 9. 数据集与视频路径配置方法

`local_settings.json` 的字段如下，全部可以留空：

| 字段 | 作用 | 留空时 |
|---|---|---|
| `python` | Python 解释器路径 | 自动查找常见环境 |
| `dataset_root` | 数据集根目录，例如 UTA-RLDD 目录或其上层目录 | 尝试 `数据集/UTA-RLDD` 默认位置 |
| `video` | 默认视频文件路径 | 尝试从 `dataset_root` 查找；找不到则让用户选择 |
| `pulse_studio` | PulseStudio-v5.exe 本地路径 | 尝试项目根目录的同名程序；不运行手环时可不填 |
| `output_dir` | 结果输出根目录 | `POS_D2_Panel/results` |

- 可以写绝对路径，也可以写相对仓库根目录的路径；
- 支持中文路径和包含空格的路径；
- 视频不需要固定名称或固定目录，可以在界面中点击「选择视频」；
- 没有数据集时，摄像头检测仍然可用；没有手环程序时，摄像头和离线视频检测仍然可用；
- 支持同名环境变量：`POS_D2_PYTHON`、`POS_D2_DATASET_ROOT`、`POS_D2_VIDEO`、`POS_D2_PULSE_STUDIO`、`POS_D2_OUTPUT_DIR`。环境变量优先于 JSON 配置。

如果数据集外层目录改名为 `我的实验数据/UTA-RLDD`，只需把 `dataset_root` 指向新的 UTA-RLDD 目录；如果标准示例视频找不到，`Demo.cmd` 会弹出文件选择窗口，不会因为路径不同而崩溃。

## 10. VS Code 打开和运行方法

1. 用 VS Code 打开 `wxc-HFUT` 仓库根目录；
2. 执行 `Python: Select Interpreter`，选择自己已有的 `rppg_env` 解释器（如 `.../rppg_env/python.exe`）或项目 `.venv`；
3. 打开集成终端，复制 `local_settings.example.json` 为 `local_settings.json`，按第 8 节填写；
4. 运行 `python POS_D2_Panel\studio.py`，或直接双击 `POS_D2_Panel\Start.cmd`；
5. 需要调试时，把工作目录设为 `POS_D2_Panel`，脚本设为 `studio.py`。

## 11. PyCharm 打开和运行方法

1. 用 PyCharm 打开 `wxc-HFUT` 根目录；
2. 在 `Settings → Project → Python Interpreter` 添加已有 `rppg_env` 的 `python.exe`，或新建 Python 3.11 虚拟环境；
3. 打开 `POS_D2_Panel/studio.py`，创建 Run Configuration：
   - Script path：`POS_D2_Panel/studio.py`
   - Working directory：`POS_D2_Panel`
   - Python interpreter：上一步的环境；
4. 准备 `local_settings.json` 后运行；或在终端执行 `Start.cmd`。

PyCharm 的 `.idea` 目录已被 `.gitignore` 忽略，个人 IDE 配置不要提交。

## 12. 双击 Start.cmd 运行方法

直接双击 `POS_D2_Panel/Start.cmd`。它通过 `launch.ps1` 运行，行为是：

1. 读取仓库根目录 `local_settings.json`（如果有）；
2. 自动查找 Python 环境（项目内 `.venv/venv/env`、当前 conda 环境、仓库附近的 `rppg_env`、仓库根目录环境目录、PATH 中的 python、`py -3.11` 等）；
3. 检查 PIL、numpy、scipy、cv2、openpyxl、matplotlib、tkinter 是否可导入；
4. 启动 `studio.py`。`Demo.cmd` 会追加 `--demo`。

如果找不到带完整依赖的 Python，脚本会给出提示并退出；日志窗口会暂停以便查看。

## 13. 离线视频检测操作说明

1. 双击 `Start.cmd` 打开平台；
2. 点击「选择视频」，选择本地视频文件（支持 mp4、mov、avi、mkv、m4v、webm 等界面列出的格式）；
3. 选择旋转方式（自动、0°、90°、180°、270°）和播放速度；
4. 点击「开始检测」；回车开始，空格暂停，Esc 结束并保存；
5. 结果默认保存在 `POS_D2_Panel/results/<时间戳>/`，也可通过 `output_dir` 修改根目录；
6. 检测过程中可查看 ROI 画面、BVP、HR 和 PRV 指标；未达到信号要求时数值留空；
7. 结束时生成 `features.xlsx` 和可用指标对应的 PNG 曲线图。

`Demo.cmd` 优先使用配置的默认视频；没有找到默认视频时会弹出视频选择窗口。离线视频不会与本次实时佩戴的手环配对。

## 14. 摄像头实时检测操作说明

1. 在左上角把输入来源切换为「电脑摄像头」；
2. 在 Windows 访问提示中允许平台使用摄像头；
3. 平台通过 `CameraNames.cs` 和 DirectShow 枚举选择彩色摄像头，优先内置/前置彩色设备；
4. 连接成功后开始检测；若连接失败，检查 Windows 隐私设置中的摄像头权限、设备是否被其他程序占用；
5. 结束并保存后生成 `features.xlsx` 与曲线图；
6. 手环未连接、未配置 PulseStudio 或没有数据集时，摄像头检测仍然可以独立使用。

当前开发环境未进行真实摄像头硬件的逐项验证，摄像头代码路径和权限提示需要在具体电脑上实测确认。

## 15. PulseStudio-v5 手环连接方法

本仓库**不包含 PulseStudio-v5.exe**：该文件没有可确认的再分发授权信息，且被 `.gitignore` 排除。请成员自行合法获取并在本地配置。

1. 把 PulseStudio-v5.exe 放在本机任意位置；
2. 在仓库根目录 `local_settings.json` 中设置 `pulse_studio`，或设置环境变量 `POS_D2_PULSE_STUDIO`；也可以放在项目根目录作为默认查找位置；
3. 启动平台后点击顶部「连接手环」；平台会通过 `PulseLink.cs` 编译/运行本地桥接程序并打开 PulseStudio 窗口；
4. 在 PulseStudio 窗口选择电脑蓝牙或 USB 串口连接手环，按原有流程订阅数据并开启采样；
5. 确认波形页持续收到 `W,PPG,ECG` 换行帧；采样率必须设为设备真实速率，默认 25 Hz 不代表硬件实际速率；
6. 等顶部出现最近 10 秒估算心率后，再使用摄像头进行同步采集；
7. 退出时平台会关闭由它启动的 PulseStudio 窗口。

PulseLink 首次运行需要 .NET Framework 4.x 的 `csc.exe` 编译 `PulseLink.cs` 为 `PulseLink.exe`（该构建产物也被 `.gitignore` 忽略）。PulseLink 通过反射读取特定版本 PulseStudio 的内部采样缓冲，PulseStudio 版本变化时可能需要适配。详细步骤与限制见[手环连接说明](docs/手环连接说明.md)。

## 16. 双路生理信号同步检测原理

- **摄像头侧**：视频帧 → 人脸检测 → 三 ROI RGB → POS_D2 Stream → BVP、HR 和 PRV 指标；
- **手环侧**：PulseStudio 接收 PPG 帧 → `wrist.py` 按接收时间与采样率缓存 → 带通、逐峰定位和 PRV 估计；
- **时间对齐**：摄像头实时采集使用 Windows 高精度计时器作为时间基准；`Comparison` 在摄像头分析块到达时，用该块的截止时刻向手环缓存截取相同结束时间的窗口；
- **窗口口径**：HR 使用 30 秒窗口；时域间期使用 30 秒，摄像头侧质量不足时按算法回退到 60 秒；LF/HF 使用 90–120 秒窗口；
- **对比结果**：每个配对窗口记录摄像头指标、手环指标和 `摄像头 − 手环` 的差值；统计表给出配对数、平均差、MAE、RMSE。

两侧均为 PPG 推算的估计值，差值只表示两种测量链路的差异，不代表对真实心率的误差；相邻窗口存在重叠；没有 ECG 作为真值，也没有硬件级同步时间戳。具体实现和当前限制见[手环连接说明](docs/手环连接说明.md)。

## 17. 生理指标含义与单位

| 指标 | 单位 | 含义（本项目的估计口径） |
|---|---|---|
| HR | bpm | 心率，由 BVP 脉搏峰间期或滤波分支估计 |
| AVNN | ms | 窗口内有效脉搏间期平均值 |
| SDNN | ms | 有效脉搏间期的标准差 |
| RMSSD | ms | 相邻脉搏间期差值的均方根 |
| LF/HF | 比值 | 基于脉搏间期低频/高频功率谱的比值估计 |

以上指标基于脉搏信号估计，尤其是 PRV 间期，不能直接当作 ECG 的 RR 间期或医学级 HRV 真值。不同窗口长度、质量回退和手环/摄像头采样差异都会影响结果。

## 18. Excel 导出文件说明

输出目录默认为 `POS_D2_Panel/results/<YYYYMMDD_HHMMSS_ffffff>/`，可通过 `output_dir` 修改根目录。

`features.xlsx`（摄像头侧）包含：

- **检测概要**：输入来源、帧数、FPS、旋转角度、有效样本数、结果说明、时间映射、窗口与用途说明等；
- **输入帧**：视频帧时间、连续片段、检测状态、分析时间、BVP、宽带 BVP、各项指标、滤波中心、候选得分、权重、质量标记等；
- **分块记录**：每个分析窗口的截止时间、中心频率、候选得分、权重、指标和质量；
- **逐搏间期**：连续片段的逐搏时间、距前搏 PPI、间期判定、峰差、参考峰支持、上升/峰顶/下降沿、定位分歧等。

对应曲线（存在有限值时生成）：`BVP.png`、`HR.png`、`AVNN.png`、`SDNN.png`、`RMSSD.png`、`LF_HF.png`。

`comparison.xlsx`（摄像头实时采集且连接手环时）包含：

- **同窗对比**：片段起点、信号截止时间、时域/频域窗口，以及摄像头、手环 PPG、摄像头减手环三组 HR/AVNN/SDNN/RMSSD/LF-HF；
- **配对统计**：每个指标的配对窗口数、总窗口数、平均差、MAE、RMSE，并附口径说明。

`test_wrist.py` 等测试脚本的输出位于 `output_dir/simulated_wrist`（默认 `results/simulated_wrist`），其中数据为合成信号，仅用于功能验证。

## 19. 常见报错及解决方法

| 现象 | 可能原因 | 处理 |
|---|---|---|
| `No module named 'PIL'` | 使用了没有依赖的系统 Python，而非 rppg_env/.venv | 在 `local_settings.json` 配置 `python`，或激活环境后运行；不要用缺少依赖的系统解释器 |
| `Start.cmd` 没有启动 / 找不到 Python | 环境位置特殊或不在自动查找范围 | 配置 `python`/`POS_D2_PYTHON`，或创建项目内 `.venv` |
| `No module named 'cv2'` 等 | 环境未安装 `requirements.txt` 中的包 | 在该环境执行 `python -m pip install -r POS_D2_Panel/requirements.txt` |
| `Can't find a usable init.tcl` | 当前 Python 缺少 Tcl/Tk 或使用了不匹配的 Conda 环境 | 使用带 Tcl/Tk 的 Python 3.11；平台代码会对特殊路径做运行目录适配 |
| 找不到默认视频 | 数据集位置/示例文件名不同或未配置 | 配置 `dataset_root`/`video`，或直接在界面中选择视频；摄像头不需要数据集 |
| 摄像头列表读取失败 | PowerShell 权限、`CameraNames.cs` 缺失或 Windows 摄像头权限限制 | 检查 Windows 隐私权限与设备占用，确认在 `POS_D2_Panel` 目录运行 |
| 手环连接失败：找不到 PulseStudio-v5.exe | 未配置或未放置本地程序 | 配置 `pulse_studio`/`POS_D2_PULSE_STUDIO`；未配置时其他功能仍可正常使用 |
| PulseLink 编译失败 | 缺少 .NET Framework 4.x、`csc.exe` 或 WPF 程序集 | 安装 .NET Framework 4.x，检查 `%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe` |
| Excel 导出失败 / 文件无法打开 | 结果文件被 Excel 占用或无写权限 | 关闭已打开的结果文件；检查 `output_dir` 是否可写 |
| 手环数据无差值 / 指标为空 | 手环或摄像头窗口数据不足、信号质量不满足要求 | 确认两台设备的采样稳定、受试者同一、手环采样率正确；等待更长窗口 |
| Git 推送被拒绝或出现冲突 | 远程分支有他人更新 | `git pull`/`git fetch` 后按 [CONTRIBUTING.md](CONTRIBUTING.md) 解决冲突并推送自己的功能分支，不要强推 |

## 20. 当前局限性与后续研究方向

- 没有 ECG 或医学级同步设备作为真值，HR/PRV 只能作为算法估计；
- 手环与摄像头没有硬件级同步时间戳，时间轴由 Windows 计时器、接收批次和设定采样率估算，蓝牙缓存、丢包和时钟漂移会影响对比；
- 手环接口依赖特定版本的 PulseStudio-v5.exe 和反射桥接，版本变化可能导致接口失效；
- 原始算法对 45/0.mp4 示例视频有专门采样路径，其他视频使用通用采样路径；
- 光照、运动、遮挡、肤色、摄像头质量和低帧率会影响信号质量；
- 当前仓库集成的是生理信号检测与对比模块，尚未包含疲劳识别模型的训练/推理代码；
- 本开发过程未进行真实手环/摄像头硬件的完整实测，合成测试只验证软件流程，不代表硬件性能；
- 后续方向：扩充受试者与场景、补充同步参考数据、研究运动伪影抑制、稳健的 ROI/质量评估、与疲劳量表或行为特征结合，并在团队其他模块中完成疲劳识别模型集成。

## 许可证与第三方说明

- POS_D2 原始算法及其许可证位于 `POS_45/POS_D2/LICENSE`，使用和再分发需遵守其中的限制；
- POS_D2 的算法思路参考了 rPPG-Toolbox 的 POS 方法，具体来源说明保留在 `POS_45/POS_D2/README.md`；
- PulseStudio-v5.exe 未随仓库分发，且未确认团队共享/再分发权限；仓库只包含我们自行编写的 `wrist.py`、`PulseLink.cs` 等对接代码；
- 不要在仓库中提交个人路径配置、数据集、视频、环境、实验结果、Token 或密码。

更多细节：

- [POS_D2 使用说明](docs/POS_D2_使用说明.md)
- [手环连接说明](docs/手环连接说明.md)
- [环境配置说明](docs/环境配置说明.md)
- [团队协作规范](CONTRIBUTING.md)
- [POS_D2_Panel 技术说明](POS_D2_Panel/README.md)
