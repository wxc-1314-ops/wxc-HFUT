# 多模态疲劳检测与腕表联动研究平台
Multimodal Fatigue Detection Studio · Windows / Python 3.11 / CPU

## 开始实验

将整个文件夹解压到 rppg_env 的同级目录。双击 Start.cmd。等待顶部显示「已加载」，选择视频后点击开始检测，或者点击电脑摄像头并允许访问。摄像头按 Windows 设备名称选取彩色前摄，系统隐私设置须允许桌面应用访问。应用不保存相机录像。Demo.cmd 自动以最快速度分析 Fold4_part2/45/0.mp4。若系统不允许运行本地 PowerShell 文件，可直接在本目录用已有 Python 执行以下命令。

```powershell
& ..\rppg_env\rppg_env\python.exe -B -X utf8 .\studio.py
& ..\rppg_env\rppg_env\python.exe -B -X utf8 .\studio.py --demo
```

目录不同可复制 local_settings.example.json 为 local_settings.json。python、dataset_root、pulse_studio 均支持相对本文件夹或绝对路径，推荐用正斜线。dataset_root 指向包含 Fold4_part2 的目录或上级目录，也可新增 video 键指定演示视频。请使用 UTF-8。路径示例与实际私有配置分开保存。依赖见 requirements.txt，另需 Tk 8.6、Windows PowerShell、.NET Framework 4.x。沿用 rppg_env，勿随意升级。模型签名对 NumPy、SciPy 等版本敏感。若中文路径下 MediaPipe 加载失败，检查 TEMP 是否指向可写的英文路径。

## 观察和保存

- 默认 active，另外三套模型只能在停止后切换。切换模型会清空当前显示，请先保存。离线可设旋转及倍速，实际速度受计算性能限制。暂停相机会造成真实时间断点，恢复后可能需要重新积累。
- 选项卡共用输入。行为和生理页点击下方卡片放大趋势，再点还原。标注开关控制轮廓和定位示意。黄色额头与双颊三角仅供定位。B 版使用全脸皮肤掩膜，只有单路 POS，无三区权重。生理页的 PRV 为视频脉搏间期估计，可能出现高值，缺测留空。
- 疲劳页显示未校准的研究分数。第一次分析需 60 秒，每 2 秒更新。窗口不合格时不可判定。最后一帧与评分时刻可能不同，请看最近有效分数及其截止秒。持续时间按相邻两次计划分析间的前一状态累计，不外推尾端。疲劳事件按连续达阈值窗口分组。默认连续 3 窗确认、冷却 60 秒，可改 confirm、cooldown。窗口高度重叠。停止提醒仅关闭后续提醒，不影响模型或记录。
- 连接腕表后在 PulseStudio 窗口自行连接设备。仅接收 PPG、ECG 数值通道，ECG 存在数值不保证设备有有效 ECG。腕表生理估计使用 PPG。生理卡片黄色数值与差值取自最近同窗记录，详细截止时刻及双方数值见 comparison.xlsx。不能确认设备测量延迟。离线不配对，提醒仅模拟。摄像头模式使用电脑界面及系统提示音，腕表无提醒下发或电刺激功能。
- 结束并保存后查看 results/时间戳。behavior、physiology、fusion、prediction 是特征和推理表。fusion 的 15Hz 表记录采样序号 k，时间为 k/15 秒，Q 为各通道质量。physiology 的 POS 表记录每次信号刷新时末一秒滤波片段，可能有空隙。wrist、comparison、alert_log、summary 分别记录接收、同窗比对、阳性窗口提醒和汇总。原 B 版 bluetooth_log 保留为禁用控制的原始日志，以 alert_log 为集成提醒记录。charts 为六张图，comparison 绿色为相机，黄色为腕表。原始视频、截图、输出表可能涉及隐私，请自行保管。

## 复测

在本目录用上述解释器分别运行 gui_test.py（本地示例，保存含人脸截图）、band_test.py（需 PulseStudio 和 .NET，使用模拟包）、verify.py（开发目录需同级原版疲劳检测研究台及默认数据集，重跑两段约 126 秒的输入与预测核对）。测试硬件前关闭其他占用设备的软件。模型清单见 weights.json。该平台仅用于科研，未验证实际驾驶场景可靠性。

