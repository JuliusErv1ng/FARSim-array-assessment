可选 2 ns 波形模型见 shape_model.md，原有默认值不变。

本版另含 2 ns 时间分箱修正。请优先阅读 timebin.md。以下为上一版记录。

# FARSim v1.0.1 波形修正版（本地验证版，2026-12-15）

在 FARSim 目录运行 python verify_bundle.py、python check_waveform.py、python run_rate.py configs/smoke.json。完整扫描使用独立输出目录，不能续接旧版结果。

默认 FARSimAPI 和阵列驱动继续使用 ring_blend_kernel_trace。两套 NPZ、等权参考场、能量指数及 RF 参数文件均未更换。

1. 忽略训练尺度小于 1e-9 的绝对方位角正余弦特征。台站绕簇射轴的方位保留，场强投影和 RF 入射方向仍使用真实方向。
2. 只在标量核模型选择邻居时，将峰值除以 (E/0.316 EeV)^1.035。输出仍使用实际能量下的目标峰值。已有阵列驱动在参考能量生成波形，随后按能量缩放，未重复修正。
3. 默认 50–200 MHz 库的目标幅度约束为带内峰值。对单位峰值形状 s 输出 s × 目标矢量 / max|B(s)|。B 在当前时间轴上去均值并按原生 FFT 频点使用 50–200 MHz 通带、8 MHz 余弦过渡。输出保留带外成分。请勿在进入 RF 前再次归一化。带内比例低于 0.001 时抛出异常，避免分母接近零。该阈值只用于数值保护。

为匹配查询峰值，首次使用带限库时按各训练标量波形的带内峰值比例转换训练 log10_peak，保持原有标准化尺度。该近似使用标量投影，无法恢复三分量极化随时间的变化。首次调用需额外计算并缓存，原 NPZ 不改写。

## 接入

- 默认预测器通过文件名识别公开等权峰值库，原始 position&efield_raw_unfiltered.mat 保留宽带峰值。其他自定义库应显式传 peak_reference="full" 或 "50_200"。
- 直接构造 WaveformInput 时请指定 energy_eev、peak_reference，缺省为 0.316 EeV 和 full。带限模式要求均匀时间轴。建议在原生 0.5 ns 上合成，之后才进行 RF 处理和重采样。分量核模型只支持宽带输入。
- prediction.result.metadata 记录 peak_reference、reference_energy_peak_uv_m、reference_to_full_ratio 和 full_peak_uv_m。原 peak_uv_m 对应输入目标。peak_reference 为 full 时比值为 1。
- 直接调用 Python 时将 farsim_py/src 和 farsim_waveform_py/src 加到 PYTHONPATH。默认路径已指向包内 data 与 responses/default。使用原版入口 run_rate.py 时自动配置。
- 远离参考环时带内比例可能很小，带外推断误差会被放大。此版未引入外区专用模型，未修改 Xmax、到时或增益。仍需 DC3 独立验证。
