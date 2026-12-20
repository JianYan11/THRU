# THRU 算法与实现说明

## 输入、输出与约定

输入 $w\in[-\pi,\pi]^{H\times W}$ 是均匀网格上的包裹相位，单位 rad。高级接口仅接受至少 2×2、全像素有限、实数二维数组；内部复制为 NumPy float64，保留原采集值。`phase` 输出是 float32，计算精度与存储精度要分开理解。

`wrap(x)=(x+\pi)\bmod(2\pi)-\pi`。不同相位加减 $2\pi$ 后的测量等价性是算法基础，但不是物理整数周正确性的证明。

## 1. TIE 相位估计

对应 `tie.py`、`tie_cupy.py`。

1. 沿水平方向把 $w$ 与左右翻转的 $w$ 拼接，再沿竖直方向与上下翻转的结果拼接，得到 $2H\times2W$ 镜像扩展。扩展改变频域边界条件，减轻原视场边缘的不连续。
2. 定义 $u=\exp(iw_\mathrm{ext})$，频域网格 $s=f_x^2+f_y^2$。
3. 计算

$$g=\operatorname{Im}\left\{\bar u\,\mathcal F^{-1}[s\mathcal F(u)]\right\},$$

$$t=\operatorname{Re}\left\{\mathcal F^{-1}[s^{-1}\mathcal F(g)]\right\}.$$

4. 在零频处将 $s^{-1}$ 设为 0，避免除零并选择一个相位常数基准。
5. 截取左上 $H\times W$，转换成 float32。

这里的 TIE 求解器是既有研究代码中的基于包裹相位的频域估计器；接口不需要两幅轴向离焦强度图，也不执行原始全息重建。

CPU 采用 float64 / complex128，使用 `fftshift` 的中心化频率网格。GPU 采用 FFT 原生频率顺序，省去位移复制；可选 float64 / complex128 或 float32 / complex64。二者镜像方式、DC 处理和 FFT 归一化一致。GPU 网格按设备、尺寸、精度缓存，LRU 最多保留 4 组；CuPy 自身的内存池和 FFT 计划缓存另行管理。

GPU 批量接口对末两维做 FFT，前面的轴是独立样本轴。高级在线接口每次处理一幅二维图。

## 2. 圆周对齐与重缠绕映射

对应 `projection.py`；GPU 等价路径位于 `pipeline.py`。

先估计 TIE 与实测相位的圆周偏置：

$$c=\arg\left(\frac{1}{HW}\sum_{x,y}\exp(i[t(x,y)-w(x,y)])\right),\qquad a=t-c.$$

再选择整数周：

$$k=\mathrm{rint}\left(\frac{a-w}{2\pi}\right),\qquad p=w+2\pi k.$$

`rint` 使用 NumPy/CuPy 的最近偶数舍入约定。投影中间计算使用 float64，整数周为 int32，最终 $p$ 为 float32。即使 TIE 为 GPU float32，圆周偏置与投影仍用 float64。

理想实数运算下 $\mathrm{wrap}(p)=w$；实际 float32 存储有有限误差。投影可以纠正 TIE 的连续相位偏差，却不能自动证明 $k$ 正确。若 $a-w$ 接近半整数周边界，小的数值差异也可能让 $k$ 改变。

`online_unwrap(..., backend="cupy")` 默认在 GPU 完成 TIE 和投影，然后下载原始估计、对齐结果和投影结果。下载是阻塞完成的，报告在线耗时包含这些传输。没有将异步提交时间误认为计算完成时间。

## 3. 困难度判定

对应 `routing.py`、`quality.py` 和 `projection.py`。

路由只使用一个指标：校正比例 `projection_changed_over_pi_2_ratio`。另外两个指标仍然计算并写入诊断记录，但不参与路由。

| 指标 | 定义 | 作用 | 触发阈值 |
|---|---|---|---:|
| `projection_changed_over_pi_2_ratio` | 所有像素中 $|p-a|>\pi/2$ 的比例 | **路由** | > 0.0025 |
| `residue_density` | 包裹相位每个 2×2 回路中非零残点的比例，分母为 (H−1)(W−1) | 仅记录 | — |
| `projected_jump_density` | 投影相位水平/竖直有效相邻边中 $|\Delta p|>\pi$ 的比例 | 仅记录 | — |

校正比例超过 0.0025 时 `is_difficult=True`，`difficulty_triggers` 记为该指标名；否则自动返回 $p$。严格使用 `>`，不是 `>=`。阈值 0.0025 取自 1,800 幅模拟图：这是没有让任何错误在线结果漏过的最大值（2026-11-10）。它是在测试数据上选定的，尚未在独立数据上验证。

残点以相邻像素间的包裹梯度构成闭合回路，绕回总相位除以 $2\pi$ 后取整；非零电荷记为残点。这里没有将阈值解释为普适概率或正确性置信度。

在线函数不计算这些路由指标，以避免让完整质量分析进入显示关键路径；离线函数每次都会计算。

## 4. 相位质量代理图

对应 `quality.tie_quality_map()`。

- TIE 一致性：$c_\mathrm{tie}=\cos^2(|\mathrm{wrap}(a-w)|/2)$。
- 局部曲率：分别计算包裹梯度的空间变化，累加为 $\kappa$；将其 90% 分位数与 $10^{-6}$ 取较大值作为尺度 $s$。
- 局部一致性：$c_\mathrm{local}=\exp(-\kappa/s)$。
- 合成：$q=0.05+0.94\sqrt{c_\mathrm{tie}c_\mathrm{local}}$。
- 残点邻域按 SciPy 默认连通结构膨胀 3 次，并将这些区域的 $q$ 上限设为 0.08。

虽然 SNAPHU 接口参数名为 `corr`，这里传入的 $q$ 是相位推导出的经验质量代理量，不是通过独立观测测得的物理相干系数。`nlooks=20` 也是继承的求解配置，而非本示例统计测得的独立视数。

## 5. SNAPHU 残差解缠与合成

对应 `residual.py`、`quality.integer_align()`。

构造残差 $r=\mathrm{wrap}(w-a)$，以 $\exp(ir)$ 作为 complex64 干涉图输入 SNAPHU，质量图为 float32，mask 为全 1 uint8。固定配置：

```python
snaphu.unwrap(
    igram, quality,
    nlooks=20.0,
    cost="smooth",
    init="mcf",
    mask=mask.astype(np.uint8),
    ntiles=(1, 1),
)
```

得到连续残差 $\delta$ 和连通域标签。合成候选相位 $v=a+\delta$，再执行：

$$n=\mathrm{rint}\left[\operatorname{median}\left(\frac{v-p}{2\pi}\right)\right],\qquad \phi_\mathrm{final}=v-2\pi n.$$

这里只移除一个全局整数周偏置，不对每个像素重新投影。因此结果与输入重缠绕一致到浮点误差范围，不保证逐位相同。保留该行为是为了与既有 THRU 一致。

精修可以在局部重新分配整数周。SNAPHU 连通域表示求解器输出的连接信息，不是生物细胞分割结果。应结合残点、跳变、连通域和图像观察判断是否接受结果。

## 6. 两种完整模式

| 模式 | 操作 | 用途 |
|---|---|---|
| 自动路由 | 在线结果 → 指标判定 → 仅困难图执行 SNAPHU | 保留原 THRU 性能与行为 |
| 强制精修 | 在线结果 → 指标判定 → 所有图执行 SNAPHU | 离线比较、人工复核、保存统一求解流程 |

`force=True` 只改变“是否调用 SNAPHU”，不会把简单图的路由标签改成困难图。比较强制模式与自动模式时应分别报告时间，不能把强制模式称为原始自动 THRU。

## 7. 与原代码的关系

`solver.py`、`tie.py`、`tie_cupy.py`、`projection.py`、`routing.py`、`quality.py`、`residual.py` 从当前研究工作区复制，保留数学过程。变化包括扁平包的相对导入、CuPy 错误提示文档路径，以及将原求解器的 SNAPHU 导入移到困难分支，以允许未安装 SNAPHU 的简单在线应用运行。

新建的 `pipeline.py` 提供输入检查、不可写快照、CPU/GPU 投影选项、在线与离线拆分、强制精修和连通域输出。`source_manifest.json` 记录复制来源和哈希。测试同时比较新 CPU 管线与保留求解器的输出，真实数据基准对两幅输入进行逐位 CPU 回归检查。
