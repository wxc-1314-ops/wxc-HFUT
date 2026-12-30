# rppg 集成平台

本分支在原始心率估计后自动复核可疑跳变。使用方法、选峰条件、同片对照和摄像头实测汇总见[心率复核说明](心率复核说明.md)。

双击 Start.cmd。离线视频与摄像头共用平台原版 Seq-rPPG 的 M_1 NumPy 推理、Welch 心率与 PRV 计算。首窗 15 秒，步长 7.5 秒，时域 PRV 至少 30 秒，LF/HF 至少 90 秒。低质诊断仅供研究。

从仓库根目录运行
```powershell
.\rppg_env\rppg_env\python.exe .\FacePhys_Panel\studio.py
```
其他环境请在 local_settings.json 指定 python。依赖见 requirements.txt。将获准使用的原始权重放在仓库根目录下 Seq_rPPG/weights/m1.h5。SHA256 为 379BE0001F571AA7106E484404B999049A640EEDDCE4F620876E71283D190371。网络来源与许可见 ../Seq_rPPG/README.md 和 LICENSE。心率指标来源见 OPEN_RPPG_LICENSE。平台版本使用真实时间戳、动态跟踪和流式尾窗回看。

行为页使用前 30 秒 EAR 的 P70 × 0.6 作闭眼阈值，至少需要 20 秒有效数据。候选事件表和 behavior.xlsx 记录眨眼、持续闭眼和张嘴。结果在 results 下按时间分目录保存。腕表对比需另外配置 PulseStudio-v5.exe。疲劳模型需单独配置兼容权重。

在本目录用相同解释器运行 test_seq.py 测试模型和模拟摄像头。历史实验文件不参与正式平台运行。
