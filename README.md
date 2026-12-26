# ComfyUI GPT Anime Denoise

把 [gpt-anime-denoise](https://github.com/CXP-2024/gpt-anime-denoise) 的图像去噪功能移植为 ComfyUI 自定义节点（基础节点 + 掩码高级节点），实现该项目**默认推荐**的方案：

> **ESRGAN 缩 60% + L0 0.001**
>
> 先用 box 滤波缩到 60% → Real-ESRGAN x4plus anime 6B 放大 → 缩回原尺寸 → L0 梯度平滑（λ = 0.001）。

用来去掉 GPT 生图（gpt-image-2 / 2.5 / 2.6、ChatGPT、Codex 内置 image_gen）在二次元和番剧画风图里留下的鱼鳞状纹理、碎片化细节和阴影，不重画画面。去噪后尺寸与原图一致。

## 安装

1. 把本目录整个放进 ComfyUI 的 `custom_nodes/`，目录名随意，例如：

   ```
   ComfyUI/custom_nodes/ComfyUI-gpt-anime-denoise/
       __init__.py
       denoise.py
       ...
   ```

2. 确认模型文件在 ComfyUI 的 `models/upscale_models/` 下：

   ```
   ComfyUI/models/upscale_models/RealESRGAN_x4plus_anime_6B.pth
   ```

   默认推荐模型只有 18 MB，可从 [Real-ESRGAN Releases](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth) 下载。本节点读取 ComfyUI 的 `upscale_models` 目录，默认模型存在时自动排在第一项。也支持该目录里 spandrel 能识别的其他 3 通道输入/输出单图像超分模型；分块优化针对 RRDB / Real-ESRGAN 结构，其他结构按整图处理。带特殊输入尺寸要求或自定义 forward 的模型可能不兼容，默认模型是测试过的路径。

3. 重启 ComfyUI。节点在 `image/denoise` 分类下，搜索 **GPT Anime Denoise**（基础节点）或 **GPT Anime Denoise Advanced**（掩码高级节点）。

依赖都已随 ComfyUI 安装（torch、numpy、Pillow、psutil、spandrel），不需要额外环境；`requirements.txt` 只声明了 spandrel。

## 用法

### 基础节点：GPT Anime Denoise

```
Load Image ──► GPT Anime Denoise ──► Save Image / Preview Image
```

节点输入：

| 输入 | 默认值 | 说明 |
|---|---|---|
| `image` | — | ComfyUI IMAGE；批量时逐张处理。 |
| `model_name` | `RealESRGAN_x4plus_anime_6B.pth` | 从 ComfyUI 的 `upscale_models` 中选择；默认文件存在时自动排在第一项。 |
| `downscale` | `0.6` | 超分前预缩比例（60%）。越小去纹理越强，细节损失也越多；上游另有两个档位可参考：80% / 45%。 |
| `l0_strength` | `0.001` | L0 平滑强度 λ。`0.0005`–`0.002` 是常用范围；`0` 跳过 L0；`0.01` 已会抹掉腮红和淡渐变。 |

输出与输入同尺寸。若输入 IMAGE 带第 4 通道（RGBA），alpha 通道原样保留，不参与去噪。注意 ComfyUI 自带的 `Load Image` 会把图片的 alpha 拆到 `MASK` 输出，这种情况下要把 alpha 接回去或使用保留 RGBA 的加载节点。单通道（灰度）IMAGE 会按 RGB 去噪后保持单通道输出（上游 CLI 则会把灰度文件输出为 RGB）。

### 高级节点：GPT Anime Denoise Advanced (Mask)

```text
Load Image ─────┐
                ├─► GPT Anime Denoise Advanced (Mask) ──► Save Image
Mask ───────────┘
```

高级节点复用基础节点的全部参数和默认值，额外接受一个 ComfyUI `MASK`：

- `mask = 1`（白）的区域完全去噪，`mask = 0`（黑）的区域保持原图；中间值按比例混合，可以直接作为柔边或部分强度。
- `mask` 批大小为 1 时自动用于整批图像；批大小与 `image` 相同时逐张配对。尺寸不同会双线性缩放到图像尺寸。
- 与基础节点一样支持批量、RGBA alpha 原样保留和灰度输入；alpha 始终不参与混合。
- mask 全 0 时直接返回原图（不加载模型）；mask 全 1 时结果等同于基础节点。
- **仍是整图计算一遍，再按 mask 混合**：避免裁剪掩码区域带来的边界差异，但耗时不比基础节点少。硬边 mask 的结果会是一条硬过渡；需要柔和过渡时，先给 mask 接 `FeatherMask` 或直接使用非 0/1 的 mask。
- 如果拿到的 mask 语义相反（白色要保留、黑色要去噪），在中间接 ComfyUI 自带的 `Invert Mask`；ComfyUI `Load Image` 的 alpha 输出是 `1 - alpha`，透明处为 1。
- 没有现成 mask 时，可以用 `Load Image` 载入一张黑白图，再接 `ImageToMask`（红色通道）得到 MASK。

节点 ID：基础节点 `GPTAnimeDenoise`，高级节点 `GPTAnimeDenoiseMasked`。

与上游命令行的关系：

- 上游默认方法（`esrgan60_l0`）的步骤、公式、参数、精度和分块策略都原样移植；在 GPU 上同样关闭 cuDNN TF32，在显存/内存不足时同样按行精确分段。
- 模型通过 ComfyUI 的模型管理器加载（与内置 `Load Upscale Model` 相同），大模型需要显存时可被换出、下次再加载；模型按路径、修改时间和设备缓存，最多 4 个。
- L0 在 CUDA / MPS 上用 `torch.fft`（MPS 因无 float64 用 float32），在 CPU 上用 numpy float64；其他设备回退到 CPU。
- 取消操作会在分块边界和 L0 的每次迭代检查；非 RRDB 的整图推理在推理前后检查，单次 PyTorch 卷积内部无法打断。
- AMD ROCm 上建议启动 ComfyUI 前设置环境变量 `MIOPEN_FIND_MODE=FAST`；节点导入时也会 `setdefault`，但自定义节点加载时 torch 通常已经加载，可能来不及生效。
- 上游的 7 种候选方法、模型自动下载、SHA-256 校验、GUI 的笔刷/套索/上色修补没有移植；此插件只做默认方案。
- 节点使用 ComfyUI 当前选择的设备（CUDA / ROCm / MPS / CPU 等）。

## 验证

两个节点在**单独克隆的 ComfyUI v0.49.3 副本**（CPU torch 2.9.1、spandrel 0.3.4）上，用 `gpt-anime-denoise/examples/` 的图片做了节点执行和完整工作流（`/prompt` API）测试：基础节点的默认参数输出与上游 CLI 的 `esrgan60_l0` **逐像素一致**；掩码节点在 mask 全 1 时同样等同，并另外验证了掩码内/外、软边、批量广播、尺寸缩放、alpha 保持、全 0/全 1，以及工作流中"左半去噪、右半保持原图"的合成结果。RGBA、批量、灰度、强制分块和错误路径也已测试。测试环境没有可用 GPU，CUDA 专门路径只做了代码级核对。详见 [TESTING.md](TESTING.md)。测试用的 ComfyUI 副本、虚拟环境和日志在 `.test/`（已加入 `.gitignore`），安装插件时**不需要**复制它。

## 许可与致谢

去噪算法、L0 实现和分块超分代码移植自 [CXP-2024/gpt-anime-denoise](https://github.com/CXP-2024/gpt-anime-denoise)（MIT，Copyright © 2026 CXP-2024）。原项目的 README 建议：

- 用本项目做出满意作品时，在简介里 credit [gpt-anime-denoise](https://github.com/CXP-2024/gpt-anime-denoise) 和作者 [hihihihi202](https://space.bilibili.com/3546568969947566)。

模型 [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) 采用 BSD-3-Clause，请遵守其许可。许可证见 [LICENSE](LICENSE)。
