# Seq-rPPG 算法模块

本目录是 `wxc-HFUT` 新增的 **Seq-rPPG** rPPG 算法模块，当前只包含：

- 网络结构 `M_1` 与 `SpectralTransform`（`model.py`）
- 单视频推理脚本：视频 → BVP 波形与心率（`inference.py`）
- RLAP 数据集训练的默认权重 `weights/m1.h5`（约 820 KB）
- 来源说明与许可证

> 状态：**仅上传算法**。尚未接入 `POS_D2_Panel` / `engine.py`，也没有修改
> `POS_45/POS_D2/` 下的原始 POS_D2 算法。后续接入会单独走分支和 PR。

## 来源

- 论文：Kegang Wang, Yantao Wei, Jiankai Tang, et al. *Camera-Based HRV
  Prediction for Remote Learning Environments*. arXiv:2305.04161.
- 上游代码：[KegangWangCCNU/PhysBench_Archived](https://github.com/KegangWangCCNU/PhysBench_Archived)
- 数据集：[KegangWangCCNU/RLAP-dataset](https://github.com/KegangWangCCNU/RLAP-dataset)
- 许可证：`LICENSE`（Responsible AI Source Code License v1.1 / RAIL 1.1）

本目录相对上游的改动：

- 只保留 Seq-rPPG 分支，去掉了 PhysBench 的其它模型、benchmark 和数据集代码；
- 把上游 `inference.py --model seq` 的流程整理成 `extract_bvp()` 函数，
  MediaPipe 人脸框、8×8 裁剪、450 帧滑窗（50% 重叠）、插值/滤波/标准化
  的逻辑与上游一致；
- 权重默认从本目录 `weights/m1.h5` 读取，不依赖上游仓库的目录结构；
- `M_1` 层名和数学结构与上游一致，权重可以直接加载。

## 输入与输出

- 输入：包含人脸的普通 RGB 视频（mp4/avi/mov 等）
- 模型输入：8×8 RGB 人脸裁剪，30 fps，450 帧一块（15 秒），块间 50% 重叠
- 输出：`Timestamp,BVP` 两列 CSV；标准化的 BVP 波形，时间轴按原视频帧率
- 终端还会打印一个基于 Welch 频谱的粗略心率值（`get_hr`）

Seq-rPPG 的参数规模约为 196K、261K FLOPs；它主要针对 HRV 任务，心率精度
并不是它的最强项（详见论文 Table III）。

## 环境

原仓库环境：Python 3.9、TensorFlow 2.12、Keras 2.12、`mediapipe==0.10.8`。
建议为本模块**单独建一个环境**，不要和平台现有的 POS_D2 环境混用。

```powershell
conda create -n seq-rppg python=3.9
conda activate seq-rppg
pip install -r Seq_rPPG/requirements.txt
```

注意：TensorFlow 2.12 要求 `numpy<1.24`，而平台 `rppg_env` 用的是
numpy 1.26.4；两者不要在同一个环境里反复升降级。上游固定的
`mediapipe==0.10.8` 在当前 PyPI 已找不到，requirements 里改用了同系列的
`mediapipe==0.10.21`（`mp.solutions.face_mesh` 接口），该版本组合尚未在
本项目内完整实测，跑不通时先记录报错再调整。

## 运行

```powershell
python Seq_rPPG/inference.py --video path\to\input_face.avi --out bvp.csv
```

可选参数：

- `--weights`：指定 m1.h5；默认使用 `Seq_rPPG/weights/m1.h5`
- `--fps`：模型推理采样率，默认 30
- `--show-wave`：用 matplotlib 显示输出波形（需要 matplotlib）

权重 SHA-256：

```text
379BE0001F571AA7106E484404B999049A640EEDDCE4F620876E71283D190371  weights/m1.h5
```

## 已知限制（来自论文与上游说明）

- 需要约 15 秒视频上下文才能出第一个 BVP 结果（450 帧）；实时使用时有启动延迟；
- 输入分辨率只有 8×8，对严重压缩、运动、低光照敏感；
- 上游 HRV 评测使用整段视频；在你们 30–60 秒滚动窗口下的精度需要自行验证；
- 不是医疗器械，不用于诊断；论文与数据的许可均为非商用/学术用途（见 `LICENSE`）。

## 许可证与引用

本目录代码来自 PhysBench_Archived（RAIL 1.1），分发时必须保留完整的
`LICENSE`，并遵守其中关于监控、医疗诊断、生成式媒体等用途的限制。
RLAP 数据集采用 CC BY-NC-ND 4.0，论文采用 CC BY-NC-SA 4.0。

引用：

```bibtex
@article{wang2023camera,
  title   = {Camera-Based HRV Prediction for Remote Learning Environments},
  author  = {Wang, Kegang and Wei, Yantao and Tang, Jiankai and Wang, Yuntao
             and Tong, Mingwen and Gao, Jie and Ma, Yujian and Zhao, Zhongjin},
  journal = {arXiv preprint arXiv:2305.04161},
  year    = {2023}
}
```
