# 测试记录

测试用的 ComfyUI 是**单独克隆的副本**（没有启动或改动 `G:\Software\ComfyUI-aki-v1` 里的 Windows 安装），测试图片和模型都来自本仓库/本机：

- 参考实现：`gpt-anime-denoise/`（上游 `denoise.py`，默认方法 `esrgan60_l0`）
- 测试图片：`gpt-anime-denoise/examples/twins_bangs_zoom.webp`（1640×862）
- 模型：从 `G:\Software\ComfyUI-aki-v1\models\upscale_models\RealESRGAN_x4plus_anime_6B.pth` 复制；SHA-256 为
  `f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da`，与上游校验值一致
- 测试环境：`.test/ComfyUI`（ComfyUI **v0.49.3**，commit `a75193d`），Python 3.10.12，**torch 2.9.1+cpu**，torchvision 0.24.1+cpu，**spandrel 0.3.4**（与用户机器上的版本一致），Pillow 12.3.0，numpy 2.2.6
- 测试机没有可用的 CUDA 显卡（`nvidia-smi` 失败），因此所有运行都在 CPU 上完成

## 结果

### 1. 基础节点与上游默认方法逐像素一致

直接把同一张 PIL 解码后的图片送入节点，和上游 `denoise.py` 的默认方法（`esrgan60_l0`，即 REAL-ESRGAN 缩 60% 后放大回原尺寸，再做 L0 λ=0.001）比较：

```
DEFAULT COMPARISON: size (1640, 862) (1640, 862) max_diff 0 differing_pixels 0
```

两边保存的 PNG 文件的 SHA-256 也完全相同：

```
7667b2df44922c529bfa7bc750c2abc85e62fc70e7af72ca3ebbfbee709ec611  reference_default.png
7667b2df44922c529bfa7bc750c2abc85e62fc70e7af72ca3ebbfbee709ec611  node_default.png
```

### 2. 基础节点行为

```
ALPHA: shape (1, 192, 192, 4) rgb_size_ok True alpha_identical True
BATCH: (2, 192, 192, 4) frame0_ok True frame1_ok True alpha_ok True
GRAY: (1, 96, 96, 1) channel_ok True
BANDING: max_diff 0 differing_pixels 0
MISSING MODEL raised helpful error: True
BAD L0 rejected: True
```

- RGBA 输入的 alpha 通道逐位不变；批量逐张处理；单通道输入保持单通道输出。
- 用 monkeypatch 强制走 8 行一条的分块路径后，192×192 的结果与整图路径 0 像素差异，覆盖了上游的“精确分块”逻辑（默认模型默认整图处理）。
- 缺少模型时抛出说明 `upscale_models` 路径的错误；负数 L0 被拒绝。

### 3. Torch FFT L0 路径

CUDA 上使用的 `_l0_torch` 路径在 CPU 上也能执行，因此与 numpy CPU 路径做了对比：

```
L0 TORCH vs NUMPY: max_abs_float_diff 1.4432899320127035e-14 max_8bit_diff 0
TF32 GUARD: True -> inside False -> restored True
TF32 GUARD: False -> inside False -> restored False
```

量化到 8 位后完全一致；`cuDNN` 的 TF32 开关在模型 pass 内被关闭，之后恢复原值。

### 4. 基础节点 ComfyUI 工作流 API（回归测试）

在独立副本里以 `main.py --cpu` 启动 ComfyUI，用 HTTP API 提交：

```
LoadImage (twins_bangs_zoom.png) -> GPTAnimeDenoise (0.6, 0.001) -> SaveImage
```

结果：

- `/object_info/GPTAnimeDenoise` 能看到节点：`GPT Anime Denoise (ESRGAN 60% + L0)`，分类 `image/denoise`，模型选项含 `RealESRGAN_x4plus_anime_6B.pth`，默认值为 `0.6` / `0.001`。
- 提交返回 HTTP 200，`status_str: success`，输出尺寸 1640×862（与输入相同）。
- 把同一张示例图无损转成 PNG 后作为输入，API 输出与上游 `denoise.py` 输出 **0 像素差异**：

```
API vs REFERENCE: max_diff 0 differing_pixels 0 of 1413680
```

补充：如果直接把上游仓库里的 WebP 交给 ComfyUI 0.49.3 自带的 `LoadImage`，工作流也能正常完成，但它用 PyAV 解码 WebP 的像素与 Pillow 不完全相同（同样输入下相对 CLI 的差异最大 14 级）。用同一 WebP 的无损 PNG 副本测试时差异为 0，说明差异来自 ComfyUI 的输入解码路径，不是节点的去噪计算。

### 5. 掩码高级节点

直接测试使用同一张示例图的 192×192 裁剪（与基础节点相同的模型、参数和默认流水线）：

```
HARD MASK: outside_identical True inside_equals_base True shape (1, 192, 192, 3)
MASK SHAPE 2D: identical True
MASK SHAPE [B,1,H,W]: identical True
MASK SHAPE [B,H,W,1]: identical True
SOFT MASK: equals lerp(original, base, mask) True
ALL-ZERO: returns original True | ALL-ONE: equals base True
RGBA: alpha_identical True rgb_outside_identical True
BATCH: shape (2, 192, 192, 3) frame0_ok True frame1_ok True
MASK RESIZE: shape (1, 192, 192, 3) left_ok True right_ok True
GRAY: shape (1, 192, 192, 1) channel_ok True
BAD MASK BATCH: mask 的批大小应为 1 或与 image 相同（1），实际为 2。
EMPTY BATCH: (0, 192, 192, 3)
MASKED TESTS PASSED
```

- 硬边 mask：mask 外与输入原图逐位相同，mask 内与基础节点结果逐位相同。
- 软边 mask：结果等于 `original * (1 - mask) + base * mask`。
- mask 全 0 返回原图（不加载模型）；全 1 等同基础节点；RGBA 的 alpha 逐位不变。
- 还覆盖了 2D / `[B,1,H,W]` / `[B,H,W,1]` 三种 mask 形状、批量广播、低分辨率 mask 的双线性缩放、灰度输入、不匹配的 mask 批大小和空批。

ComfyUI 工作流 API（同一次启动，先跑基础节点回归测试，再跑掩码节点）：

```
LoadImage(twins_bangs_zoom.png) ─────────────────────────────┐
                                                             ├─► GPTAnimeDenoiseMasked -> SaveImage
LoadImage(mask_left.png) -> ImageToMask(red channel) ────────┘
```

`mask_left.png` 左半边 820 像素为白色（mask=1）、右半边为黑色（mask=0）。结果：

```
NODE: GPTAnimeDenoiseMasked | GPT Anime Denoise Advanced (Mask) | image/denoise
INPUTS: ['image', 'mask', 'model_name', 'downscale', 'l0_strength']
STATUS: {'status_str': 'success', 'completed': True, ...}
MASKED API: max_diff 0 differing_pixels 0 | left(mask=1) max 0 | right(mask=0) max 0
MASKED API TEST PASSED
```

输出与预期合成（左半 = 上游默认结果，右半 = 原图）逐像素一致。基础节点回归测试的 API 输出与上游仍是 0 像素差异。

## 没有覆盖的部分

- 没有在 CUDA / ROCm 显卡上实际运行：测试环境没有可用的 GPU。模型加载使用 ComfyUI 内置 `Load Upscale Model` 相同的 `CoreModelPatcher` + `load_models_gpu` 流程，超分数值代码与上游相同；CUDA 的 TF32 开关和 `torch.fft` L0 路径只做了代码级验证与 CPU 上的 torch 路径验证。
- 没有启动或修改 Windows 上的 `G:\Software\ComfyUI-aki-v1`，只读取了它的版本、接口和模型。

## 复现

测试脚本和日志在 `.test/`（已加入 `.gitignore`）：

- `.test/test_direct.py`：节点 vs 上游默认方法的完整对比
- `.test/test_extra.py`：alpha、批量、灰度、强制分块、错误路径
- `.test/test_torch_l0.py`：torch FFT L0 与 TF32 开关
- `.test/test_masked.py`：掩码节点（内/外、软边、批量、形状、缩放、alpha、错误路径）
- `.test/run_api_both_test.sh` + `.test/api_client.py` + `.test/api_masked_client.py`：独立 ComfyUI 副本里基础节点和掩码节点的工作流 API 测试
- `.test/results/`：输出 PNG；`.test/results_*.log`、`.test/server.log`：运行日志
