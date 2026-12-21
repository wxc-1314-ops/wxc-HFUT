# B 版疲劳检测研究台

本目录提供本次训练的 B 版。默认使用**独立测试版**。研究台逐帧提取行为和生理特征，按时间顺序输入 LSTM 和四头注意力网络，汇总窗口内各有效时间步的预测。原集成版的入口和 POS_D2 面板仍保留在仓库根目录。

**仅供研究演示。** 当前模型仍有漏报，分数未经概率校准。腕表功能用于信号对照，模拟测试通过不能代表硬件联调完成。B 版不向腕表发送刺激指令。

## 在 Windows 上运行

请检出整个 `feature/framework-b-lstm-mha` 分支。B 版会从仓库根目录的 `POS_D2_Panel` 读取通用路径配置。用 VS Code 打开仓库，在 PowerShell 终端执行以下命令。建议使用 64 位 Python 3.11，包含 Tk 图形组件。

```powershell
cd .\framework_B
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\wxc-HFUT-B\challenge\requirements-local.txt
.\.venv\Scripts\python.exe .\check_release.py
.\启动B版.cmd
```

已有环境可以通过 `$env:HFUT_B_PYTHON` 指向相应的 `python.exe`。启动脚本优先使用该变量，接着查找项目虚拟环境，最后尝试系统的 `python`。推理依赖和代码版本会参与特征签名校验，请使用[已验证的依赖版本](wxc-HFUT-B/challenge/requirements-local.txt)。如果曾为其他副本设置 `HFUT_B_RUN_DIR`，请在当前终端清除该变量后检查。

1. 保持默认模型，点击**选择视频**，选择有权使用、面部清晰且长于一分钟的本地录像。也可以点击**打开相机**。基础运行无需腕表。
2. 首个评分窗口长 60 秒。之后每 2 秒刷新一次。窗口重叠，连续刷新不能作为独立测试样本。过短或有效画面不足的窗口可能没有分数。
3. 等待文件回放结束或点击**停止并保存**。在**预测表**中查看各窗口的分数，在**结果目录**中查看行为、生理、融合特征和性能表。结果默认放在 `run/results/` 下的独立会话目录中。

也可以从本目录直接使用命令行，把引号内的文件名换成实际视频路径。

```powershell
.\.venv\Scripts\python.exe .\wxc-HFUT-B\challenge\pipeline.py --video ".\example.mp4"
```

## 四套模型的用途

| 界面选项 | 权重目录 | 用途 |
| --- | --- | --- |
| 独立测试版 | `run/models/active` | 默认模型，保留按人留出的评估边界 |
| 点积实验版 | `run/models/qk` | 观察点积注意力训练设置的影响 |
| 论文校正版 | `run/models/paper_pose` | 按[额头点与头姿约定](wxc-HFUT-B/docs/论文校正版约定.md)计算输入 |
| 全量复训版 | `run/models/all` | 全量训练后的演示模型，不能用参与训练的样本报告独立成绩 |

每个目录中的 `fusion.pt` 和 `selected.json` 配套使用。部署文件保留网络参数、特征缩放、阈值和必要配置，移除了训练及测试人员清单、视频和姿态文件指纹。文件哈希随重新封装改变。`check_release.py` 校验四套权重与代码版本、模型角色和发布字段，不使用摄像头、腕表或训练数据。

## 算法与自检

- [十维特征](wxc-HFUT-B/challenge/features.py) 包含 EAR、MAR、PERCLOS、Pitch、Roll、HR、AVNN、SDNN、RMSSD 和 LF/HF。按 15 Hz 时间网格组织数据，缺失信号保留质量标记。
- [时序融合](wxc-HFUT-B/challenge/model.py) 将 900 个采样位置汇总为 30 个时间步。默认采用 128 单元单向 LSTM、四头注意力、逐步分类和整窗汇总。研究台拒绝仅使用末查询的实验权重。
- [整段回放](wxc-HFUT-B/challenge/full_record.py) 区分定时窗口、片尾状态和整段汇总。窗口结果见 `prediction.xlsx`，逐帧融合数据见 `fusion.xlsx`。
- [训练配置](wxc-HFUT-B/challenge/recipe.json)、[训练实现](wxc-HFUT-B/challenge/train.py)和[评估约定](wxc-HFUT-B/docs/评估约定.md)供复核。原论文与 V2 对照代码分别放在 `thesis_ref` 和 `reference_v2` 中。历史实验还依赖本地分组名单、对应特征缓存和原对照记录。重现实验时应另建工作副本，使用自行授权的输入，避免覆盖已登记的推理权重。离线头姿脚本通过 `HFUT_VIDEO_ROOT` 读取视频根目录。

以下回归检查使用构造数据，在当前目录运行即可。它们检查计算流程、导出、片尾处理和腕表解析，不评价模型准确率。

```powershell
New-Item -ItemType Directory -Force .\run\checks | Out-Null
.\.venv\Scripts\python.exe .\wxc-HFUT-B\challenge\check_algorithms.py
.\.venv\Scripts\python.exe .\wxc-HFUT-B\challenge\check_interface.py
.\.venv\Scripts\python.exe .\wxc-HFUT-B\challenge\check_full_record.py
.\.venv\Scripts\python.exe .\wxc-HFUT-B\challenge\check_wrist.py
```

原始视频、受试者逐条记录、本机配置、Excel 结果和训练环境均未打包。腕表组件沿用仓库现有的本机配置方法，详见[环境配置说明](../docs/环境配置说明.md)。头姿模板相关授权见 [MediaPipe 许可证](wxc-HFUT-B/docs/MediaPipe-LICENSE.txt)。
