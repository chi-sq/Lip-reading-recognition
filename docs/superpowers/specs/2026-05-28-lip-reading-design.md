# 唇语识别系统 — 设计方案

## 概述

面向听障人群的中文普通话唇语识别桌面应用，输入说话视频（实时摄像头或离线文件），输出汉字文本。后续将扩展文本→语音（TTS）能力。

## 核心设计决策

- **拼音中间层：** 唇语先预测拼音，再通过语言模型转换为汉字，解决中文同音异形问题
- **模块化 Pipeline：** 人脸检测 → 唇部 ROI → 视觉编码 → 序列解码 → 语言模型，每层独立可替换
- **先单词后句子：** 训练分两个阶段，单词级验证架构可行性，句子级扩展上下文理解

## 架构

```
摄像头/视频 → 人脸检测 → 唇部ROI提取 → 3D CNN视觉编码 → Conformer序列建模 → 拼音解码 → 语言模型 → 汉字文本
```

### 模块职责

| 模块 | 职责 | 技术选型 |
|------|------|----------|
| lip_detect | 人脸检测 + 468点网格 → 唇部关键点 → 裁剪 ROI | MediaPipe Face Mesh |
| video_encoder | 唇部 ROI 帧序列 → 时空特征向量 | 3D ResNet-18 + TCN |
| seq_decoder | 时空特征向量 → 拼音 token 序列 | Conformer + CTC/Attention |
| lm_decoder | 拼音序列 → 汉字文本 | 预训练 BERT (bert-base-chinese) + beam search |
| inference | 串联 Pipeline，支持实时流 & 离线文件 | ONNX Runtime / TorchScript |
| desktop | 桌面 UI | PySide6 |

### 密钥模块设计：拼音中间层

输入：视觉编码器输出的特征序列
输出：拼音序列（无声调），如 `wo ai ni`

原因：中文大量同音字，同一口型对应多个汉字。将发音识别和语义消歧解耦——卷积/Transformer 负责从唇形推断发音，语言模型负责在候选字中选择语义正确的。

### 密钥模块设计：语言模型

输入：拼音序列
输出：汉字文本

使用预训练 bert-base-chinese，以拼音为输入，beam search 解码出最可能的汉字序列。该类模型无需额外训练，加载权重即可使用。

## 数据管线

### 数据集

| 数据集 | 类型 | 规模 | 用途 |
|--------|------|------|------|
| LRW-1000 | 单词级 | ~1000 词类，50万+ 样本 | 阶段一：训练视觉编码器 |
| CMLR | 句子级 | ~10万 句子 | 阶段二：训练 Conformer 序列解码器 |

### 预处理流程

视频 → 人脸检测 → 唇部 ROI 裁剪 (96×96, 灰度) → 帧归一化 → 时间窗口 (75帧/3秒) → DataLoader

### 数据增强

随机裁剪、水平翻转、时间变速(0.9x–1.1x)、亮度抖动、随机擦除

## 训练策略

### 三阶段训练

1. **阶段一 (单词级)：** LRW-1000 训练 3D ResNet-18 + 拼音分类头。冻结分类头，仅训练编码器获取高质量视觉特征。在 M5 上可行（模型 ~33M 参数）。
2. **阶段二 (句子级)：** 冻结编码器，CMLR 训练 Conformer 序列解码器。小参数版本 Conformer (~20M)。在 M5 上可行，但 batch size 受限（建议 ≤4）。
3. **阶段三 (联合)：** 解冻全部，低学习率微调 + 接入语言模型，端到端验证。

### 评估指标

- CER (Character Error Rate) — 字符错误率
- WER (Word Error Rate) — 词错误率
- 实时推理延迟 (ms) — 目标 <100ms/帧

## 硬件要求

### MacBook M5

| 场景 | M5 (16GB) | M5 (24GB+) |
|------|-----------|------------|
| 推理 | 流畅 (Neural Engine + MPS) | 流畅 |
| 单词级训练 (LRW-1000) | 可行 (batch≤8) | 可行 (batch≤16) |
| 句子级训练 (Conformer) | 吃力 (batch≤2) | 可行 (batch≤4) |
| 语言模型 | 直接加载预训练权重，免训练 | 同左 |

如遇句子级训练瓶颈，可考虑云端 GPU (Colab/AutoDL) 辅助。

## 目录结构

```
lip-reading/
├── data/                 # 数据集下载和预处理
├── src/
│   ├── detect/           # MediaPipe 人脸检测 + 唇部ROI
│   ├── encoder/          # 3D ResNet-18 视觉编码器
│   ├── decoder/          # Conformer 序列解码器
│   ├── lm/               # 拼音→汉字 语言模型
│   ├── inference/        # 推理引擎
│   └── utils/            # 通用工具(logging, config, metrics)
├── models/               # 预训练权重存放
├── scripts/              # 训练/评估/数据准备脚本
├── desktop/              # PySide6 桌面应用
├── configs/              # YAML 配置文件
├── tests/                # 单元测试
└── docs/                 # 文档
```

## 核心依赖

```
pytorch, torchvision, mediapipe, opencv-python,
transformers, pypinyin, numpy, PyYAML, pyside6
```

## 后续扩展

- **文本→语音 (TTS)：** 拿到汉字文本后，VITS/ChatTTS 等中文 TTS 模型可直接合成语音
- **直接唇语→语音：** 跳过文本中间层，端到端预测 mel-spectrogram，但需要更多训练数据和算力，暂不列入首期