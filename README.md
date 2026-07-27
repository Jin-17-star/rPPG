# 实时 rPPG 非接触式心率检测

本项目通过普通 RGB 摄像头估计心率。SCRFD 只负责人脸检测、5 个关键点和 ROI
定位；GREEN 方法从皮肤颜色随时间的微弱变化中提取 rPPG 信号；Welch 功率谱在
50–160 BPM 范围内寻找主峰并估计心率。该程序是工程与教学用途的基线实现，不能
替代医疗设备或医学诊断。

## 功能

- 使用 InsightFace `buffalo_l` 中的 SCRFD 检测模块，仅启用
  `CPUExecutionProvider`
- 多人场景选择面积最大的人脸，并对 xyxy 人脸框和 5 点分别做 EMA 平滑
- 每 5 帧检测一次，中间帧复用最近的平滑结果
- 从额头、左脸颊和右脸颊提取独立 RGB 均值，排除过暗、过亮像素
- 用 `time.perf_counter()` 保存真实时间戳，维护最近 12 秒滑动窗口
- 非均匀采样重采样、线性去趋势、Butterworth 带通、Welch 心率估计
- 最近 5 个合法 BPM 的中位数平滑及质量门控
- OpenCV 单窗口界面、信号/频谱面板、状态机、摄像头切换和 CSV 导出

## 项目结构

```text
rppg/
├── main.py                 # 摄像头、状态机、按键和模块编排
├── config.py               # 集中配置
├── face_detector.py        # SCRFD、平滑、ROI、RGB 提取
├── rppg_processor.py       # 滑窗、信号处理、BPM、质量和 CSV
├── display.py              # OpenCV 主界面及信号面板
├── requirements.txt
├── README.md
├── .gitignore
├── tests/
│   ├── __init__.py
│   └── test_core.py
└── outputs/
    └── .gitkeep
```

## 环境与安装

直接使用已存在的 `rppg` Conda 环境，不需要新建环境：

```powershell
conda activate rppg
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

第一版故意不使用 CUDA、cuDNN、PyTorch、TensorFlow、MediaPipe 或
`onnxruntime-gpu`。

## 启动

```powershell
conda activate rppg
python main.py
```

首次运行时 InsightFace 可能自动下载 `buffalo_l` 模型。模型通常保存在：

```text
C:\Users\用户名\.insightface\models\
```

启动后先让人脸进入画面，按 `S` 开始测量。至少等待 10 秒后才会尝试显示心率；
质量为 `INVALID` 或 `POOR` 时不会显示一个看似精确的 BPM。

## 按键

| 按键 | 功能 |
|---|---|
| `S` | 开始或重新开始测量 |
| `D` | 显示或隐藏信号/频谱面板 |
| `F` | 将当前会话保存为 `outputs/rppg_YYYYMMDD_HHMMSS.csv` |
| `R` | 重置 RGB、BPM 历史和状态 |
| `C` | 释放当前摄像头并切换摄像头编号 |
| `Esc` | 释放资源并退出 |

按键不区分大小写。没有数据时按 `F` 只会显示提示，不会报错。

## 测试

```powershell
conda activate rppg
python -m compileall .
pytest
```

单元测试不需要摄像头或 SCRFD 模型，覆盖 bbox/ROI、安全空输入、BGR→RGB、
平滑、非均匀与重复时间戳、滤波、常数/NaN/带外信号以及 1.2 Hz（72 BPM）
模拟信号。

## 测量建议

- 正对摄像头，让脸部在画面中占较大区域
- 保持头部与表情稳定，至少等待 10 秒
- 使用明亮、稳定、均匀的正面光，避免强背光
- 避免 PWM 频闪光源和显示器快速变化的光照
- 不要在测量过程中触碰或移动摄像头

## 常见问题

### 摄像头打不开或被占用

关闭会议软件、浏览器等可能占用摄像头的程序，检查 Windows 隐私权限。也可按
`C` 尝试下一个摄像头编号。

### SCRFD 模型下载失败

确认网络可访问 InsightFace 模型地址，并检查
`C:\Users\用户名\.insightface\models\` 是否可写。下载中断时可能需要删除不完整
的 `buffalo_l.zip` 后重试。

### onnxruntime 导入失败

确认激活的是 `rppg` 环境，然后重新运行
`python -m pip install -r requirements.txt` 和 `python -m pip check`。本项目应安装
CPU 版 `onnxruntime`，不要同时保留冲突的 GPU 包。

### 一直检测不到人脸

确保脸部无遮挡、尺寸至少约 120×120 像素、光照充足，并确认模型已完整加载。

### BPM 长时间不稳定

保持头部静止，移除频闪光源，增加正面均匀光，并让脸部更靠近摄像头。短于
10 秒的数据不会输出结果。

### 信号质量一直较差

质量会同时考虑检测置信度、脸部大小、有效 ROI/像素、信号时长、标准差、频谱
主峰和近期 BPM 稳定性。先改善光照与稳定性，再重新按 `S` 采集。

## 已知限制与升级方向

第一版只支持 GREEN、CPU 推理和基于人脸框比例的 ROI，对运动、表情、肤色变化
与复杂光照较敏感。优先升级方向是 POS/CHROM、基于 5 点的人脸对齐、ROI 质量
加权、运动伪影检测、GPU 推理，以及使用参考心率设备进行系统验证。
