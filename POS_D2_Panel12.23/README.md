# POS_D2 可视化平台（12.23 最新版）
本目录为 12.23 最新集成平台；训练交接见根目录 docs/12.23/模型训练交接说明.md 与 	raining/README.md。在当前目录双击 Start.cmd（或 Demo.cmd）。启动脚本会自动寻找可用的 Python 环境并检查依赖。Demo.cmd 优先使用 local_settings.json 配置的视频或数据集中的默认视频，找不到时会弹出视频选择窗口。回车开始，空格暂停离线视频，Esc 结束保存，输出默认在 POS_D2_Panel12.23/results（可通过 local_settings.json 的 output_dir 修改）。

平台直接导入相邻 POS_45/POS_D2 的代码。示例视频用自动旋转或 180° 时由原版 video.frames 采样。其他文件与摄像头由平台获取三区 RGB 并按 12.5 Hz 对齐后送入同一 Stream。未增加指标保持。摄像头需授权。无同步参考，结果仅供研究。

本仓库保留 `POS_D2_Panel12.23/` 与 `POS_45/POS_D2/` 的相对位置，包含平台和原版算法运行所需的代码文件，不包含 `数据集/`、`rppg_env/` 和运行输出。可以将本仓库克隆到新目录使用：启动脚本会自动查找项目内 `.venv`、当前 conda 环境、仓库附近的 `rppg_env` 或 PATH 中的 Python，并验证依赖；也可以直接激活自己的环境后运行 `python studio.py`。请勿覆盖已有项目。

## 协作开发环境

首次克隆后，在 `POS_D2_Panel12.23` 目录创建带 Tcl/Tk 的 Python 3.11 虚拟环境并安装依赖：

```powershell
cd POS_D2_Panel12.23
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python studio.py
```

装好 `.venv` 后也可以直接双击 `Start.cmd` 或 `Demo.cmd`。如果你的环境名字或位置比较特殊、或者要固定默认视频/数据集，可以在仓库根目录把 `local_settings.example.json` 复制为 `local_settings.json`，填写 `python`、`dataset_root`、`video`、`pulse_studio`、`output_dir` 字段（详见[仓库根目录 README](../README.md) 与[环境配置说明](../docs/12.23/环境配置说明.md)）；也可以用 `POS_D2_PYTHON`、`POS_D2_DATASET_ROOT`、`POS_D2_VIDEO`、`POS_D2_PULSE_STUDIO`、`POS_D2_OUTPUT_DIR` 环境变量。`local_settings.json` 不会提交到仓库。

- `数据集/` 不在仓库中，也不要求固定的文件名或目录结构。界面中点击「选择视频」可任选本地视频；`Demo.cmd` 没有默认视频时会弹出选择窗口。想每次自动运行某个视频，就在 `local_settings.json` 中设置 `video` 或 `dataset_root`。
- `results/` 是默认运行输出，已被 `.gitignore` 忽略；测试视频、数据集等不要提交。`verify.py`、`test_wrist.py` 是开发自检脚本，需要参考数据，普通使用不需要运行。
- 日常协作流程：

  ```powershell
  git pull
  git switch -c feature/功能名
  # 修改并本地运行验证
  git add <本次修改的文件>
  git commit -m "说明本次改动"
  git push -u origin feature/功能名
  ```

  推送后在 GitHub 上发起 Pull Request 合并到 `main`。

## PulseStudio-v5 手环同步对比

本仓库不包含 PulseStudio-v5.exe（来源及再分发权限未确认）。请由成员自行合法获取该程序，并在仓库根目录 `local_settings.json` 的 `pulse_studio` 字段配置其路径，或设置环境变量 `POS_D2_PULSE_STUDIO`；未配置时平台的其他功能仍可正常使用，点击「连接手环」会提示找不到程序。双击 POS_D2_Panel12.23/Start.cmd，点击顶部“连接手环”。请用这个按钮打开脉迹窗口，单独运行的脉迹进程不会传数据。已有程序占用串口时请先断开。平台关闭时会关闭由它启动的脉迹窗口。

1. 在脉迹选择电脑蓝牙或 USB 串口，按原操作连接手环、订阅数据特征并开启采样。确认波形页持续收到 W,PPG,ECG 换行帧，将波形采样率设为设备真实速率。界面默认值 25 Hz 不代表硬件实际速率。支持该协议，未实现只发标准心率读数的设备。采样时不要清空、切换设备或更改采样率。
2. 顶部出现最近 10 秒估算心率后，再选电脑摄像头并授权。保持同一受试者，建议连续采集 2 分钟以上。离线视频不与本次实时佩戴配对。
3. 绿线为摄像头，黄线为手环。卡片主值为摄像头，下方为同窗手环值和摄像头减手环的差。HR 使用 30 秒，时域间期使用 30 秒或随 D2 回退到 60 秒，LF/HF 使用 90 至 120 秒。手环数据不足或摄像头数据不足时差值留空。手环最新 10 秒 HR 与对比卡片口径不同。
4. 结束并保存，打开结果查看 comparison.xlsx。第一张表记录同窗数值与差，第二张表记录有效配对数、平均差、平均绝对差和均方根差。原 features.xlsx 仍为摄像头结果。两侧均为估算值，配对差不代表对真实心率的误差。相邻窗口有重叠。

手环侧从原始 PPG 带通和逐峰定位计算 PRV，未用 ECG 作为真值。没有硬件同步时间戳，平台根据 Windows 高精度时钟、接收批次和设定采样率估算时轴，蓝牙缓存、丢包和设备时钟漂移仍有影响。间断超过 1 秒重建缓存。原始手环波形不写入文件。应用通过 PulseLink.cs 读取特定版本的脉迹内存采样缓冲，版本改变时可能需要适配。首次点击连接使用 Windows .NET Framework 4.x 编译本地桥接程序。

可在 POS_D2_Panel12.23 目录运行 `python -B test_wrist.py --preview`，用默认视频模拟摄像头并注入独立的 75 bpm 合成信号。输出在 `output_dir/simulated_wrist`（默认 `results/simulated_wrist`），仅用于功能测试，不代表真实硬件验证。

## 行为特征标签页

使用 MediaPipe 0.10.21。开始检测后点击顶部「行为特征」，离线视频和相机共用主窗口已旋转的输入帧。点击顶部生理特征或行为特征原位切换，左侧视频不变。点击卡片切换下方详细曲线。长时间趋势抽样显示，逐帧值保存到结果目录 behavior.xlsx。角度单位为度，Closed 为闭眼标记，PERCLOS 为最近最多 30 个连续有效帧中闭眼帧百分比。未检出人脸时留空并断开统计。

前 30 秒内筛选至少 20 秒有效样本，使用 EAR 第 70 百分位乘 0.60 锁定阈值，回算标定时段。标定失败时仍显示 EAR、MAR 及姿态，检查光照和角度后重新开始。手动旋转方向会影响关键点和标定结果。行为检测不输出疲劳分类。


## 疲劳判定

第三个标签页共用输入。fatigue.xlsx 保存当前帧五项行为特征与当时最近已提交的 D2 五项生理指标，标记生理数据截止时间（约滞后 4 秒，块间复用，尾部补齐不回写实时判定）。使用 P70 标定回算前 30 秒的 PERCLOS。未生成的指标留空，信号缺失、换段会重置连续完整窗口。手环数据独立对照。原界面显示的 BVP、融合权重、阈值与其他面部指标不参与十维输入。

lstm_mha_ten.py 只保留原始十维模型的网络定义。需要 PyTorch，按真实权重核对 fatigue_model.example.json 后另存 fatigue_model.json，填写权重路径及训练列序。示例的 900 帧来自原脚本目录名称，列序为候选顺序，必须先核验。当前支持严格匹配的 state_dict、逐窗逐列 MinMax、最后时间步、sigmoid 分数大于 0.5 判疲劳，约每 2 秒刷新。未提供权重或配置不匹配时无分类。需要确认原训练缺失处理和采样策略。缺少 LF/HF 等任一通道时可能长期无法满足连续窗口要求。

腕表仅接收，疲劳事件记录本机提醒、接收状态和未发送标记。无电刺激、硬件回执或自动控制。离线不发送提示音。仅供研究。

### 本机分级提醒和腕表同步记录
摄像头模式首次判阳显示一级提示，连续判阳满 10 秒、30 秒分别请求电脑提示音和警示音。声音冷却 15 秒。恢复非疲劳、信号缺失或预测间隔超过 3 秒重置。时长为实验设置，不代表疲劳严重程度。离线仅模拟记录。关闭本机提醒后继续记录。每次等级变化记录判定时腕表最近一包的包龄和该包截止的 10 秒 PPG 心率，超过 1 秒视为中断。该值未补偿设备和 D2 延迟，仅作事件上下文。无设备发送或回执。测试命令为 python -B test_local_alerts.py，使用合成数据和模拟声音调用。
