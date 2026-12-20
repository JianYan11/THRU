# 在线显示与离线研究的系统集成

## 1. 在线显示关键路径

推荐流程：采集 → 全息重建/取得包裹相位 → `online_unwrap()` → 显示。保存原始相位可由独立 I/O 工作线程处理。SNAPHU 放在离线任务中，不在相机回调或 GUI 主线程中运行。

```python
from thru import online_unwrap

# acquire_wrapped_frame 与 display_phase 由仪器系统实现。
for frame_id, wrapped in acquire_wrapped_frame():
    preview = online_unwrap(wrapped, backend="cupy", precision="float32")
    display_phase(preview.phase, frame_id=frame_id)
    # 将 wrapped 的副本、frame_id、时间戳和采集参数交给保存队列。
```

上述是集成伪代码，两个相机/显示函数不是本包提供的接口。可运行的显示示例为：

```bash
python examples/live_preview.py --backend cupy --precision float32
```

该脚本回放仓库中的两张真实静态图。`--frames /path/to/frames` 可读取指定目录下的 NPZ 文件，每个文件必须有 `wrapped` 键。为方便小规模演示，脚本预加载所有帧；长视频或实际采集应改为逐帧读取或有界队列，不能无限缓存数据。

首次 CUDA 上下文、内核编译和 FFT 计划创建可能比稳态慢。启动采集前按实际尺寸和精度预热。不要只测一个异步 GPU 调用的提交时间；高级接口返回前完成结果下载，已包含同步。

## 2. 帧率、延迟与负载

在线计时包含输入验证和复制、TIE、投影和主机结果传输。它不包含重建、相机传输、绘图、文件编码或磁盘 I/O。

- **算法延迟**：单帧从输入数组进入函数到结果可用的时间。
- **显示延迟**：还包括排队、GUI 更新和刷新。
- **采集帧率**：由曝光、相机及采集链路决定，不能用算法耗时直接替代。

采集比处理快时，显示队列可采用“只展示最新帧”的策略，并明确记录丢弃的预览帧。用于定量分析的原始相位保存策略需要独立设计，不能把丢弃预览帧等同于允许丢失实验数据。

`OnlineResult` 包含多幅主机数组，便于离线复用，具有相应内存成本。不要为长序列永久保留每一帧的整个状态；及时显示并释放，原始相位与必要元数据持久化即可。

## 3. 离线精修

```python
import json
import numpy as np
from thru import online_unwrap, refine_offline

with np.load("recorded_frame.npz", allow_pickle=False) as f:
    wrapped = f["wrapped"]

# 离线重新从原始相位计算 float64 状态。
preview = online_unwrap(wrapped, backend="cupy", precision="float64")
result = refine_offline(preview, force=True)
np.savez_compressed("processed_frame.npz", wrapped=wrapped,
                    projected=preview.phase, phase=result.phase,
                    conncomp=result.conncomp)
with open("processed_frame.json", "w", encoding="utf-8") as f:
    json.dump(result.diagnostics, f, ensure_ascii=False, indent=2)
```

CPU 环境可改为 `backend="cpu"`。对于大批量离线任务，可先逐图运行并记录失败；是否并行运行多个 SNAPHU 进程应依据内存和 CPU 资源单独测试。本仓库的基准故意串行执行，避免多进程争用污染计时。

## 4. 建议保存的研究记录

每帧至少保存：原始包裹相位、唯一帧号/采集时间、单位、成像波长、像素尺寸及放大倍率等已知采集参数；处理时保存源码版本、环境版本、TIE 精度、投影后端、路由阈值、SNAPHU 参数、是否强制精修、质量与连通域诊断。

对可能用于后续发表或定量比较的结果，应保留 CPU64 与 GPU64 的对照样本、处理失败记录和人工复核结论。不要仅保存颜色渲染 PNG；NPZ 中的数值相位才是可继续分析的数据。

相位常数及整数周基准在逐帧求解中可能改变。如果需要追踪时间序列的细胞厚度变化，需要额外的稳定背景/参考区、配准与跨帧基准对齐。本仓库未自动解决这些问题。

## 5. 常见问题

**输入是 8 位灰度相位图怎么办？** 先确认灰度到 rad 的编码关系。只有知道编码才能还原相位；不要直接把 0–255 当作相位。不要用 PNG 颜色图作为定量输入。

**有 NaN、孔洞或坏像素怎么办？** 高级接口会拒绝这些数据。应明确采用适合的有效区/插值/掩膜策略并重新验证；当前接口不宣称支持缺失区域的定量解缠。

**GPU 报 CUDA / NVRTC / 头文件错误怎么办？** 核对驱动、CUDA 运行库、CuPy 包种类与版本，在目标环境执行 `cupy.show_config()`，按官方安装文档修复。不要同时安装 `cupy`、`cupy-cuda12x` 等冲突包。

**内存不足怎么办？** TIE 有 4 倍像素的镜像阵列和 FFT 临时缓冲。减少批量大小，避免并发占用同一 GPU，检查 CuPy 内存池与 FFT 计划缓存。改变分块方式会改变边界条件，不能未经验证就把分块结果视为全图等价结果。

**为什么简单图强制 SNAPHU 后结果发生变化？** “简单”只是当前指标未触发阈值；强制精修引入了额外优化。变化不自动意味着更正确，应检查变化图及实验参考。

**为什么 float32 投影一致而精修不同？** 微小残差/质量图差异可能改变离散优化中的整数周分配。预览与离线定量使用不同的精度要求；记录精度，并以 float64 及 CPU 对照复核。

**为什么不直接声称实时 30 FPS？** 实时能力取决于图尺寸、显卡、精度、重建和显示成本。本仓库报告实测算法时间与计算 FPS，仪器端到端帧率需要实际采集测试。
