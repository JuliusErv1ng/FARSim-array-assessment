# FARSim 波形修正版 · 2 ns 输出

在上一版波形修正版上增加 ZHAireS 时间分箱。仅 kernel_trace、ring_blend_kernel_trace 的等间隔 2 ns 输出自动启用。原生 0.5 ns、默认阵列扫描配置及 RF 内部采样不变。需要模拟 ZHAireS 2 ns 输出时，显式指定 2 ns 时间轴。不要对已经分箱的场再做同一操作。

```python
import numpy as np
from farsim_waveform import FARSimAPI, FARSimAPIConfig, PrimaryParticle
api = FARSimAPI(FARSimAPIConfig(t_axis_ns=2.*np.arange(1024)-250.))
shower = PrimaryParticle(.316, 72., 90.)
station = dict(x_m=0., y_m=0., first_bin_center_ns=-235.)
p = api.waveform_at(shower, **station)
labels = p.t_ns - p.t_ns[0] + p.result.metadata['first_bin_center_ns']
voltage = api.voltage_at(shower, **station)
```

- first_bin_center_ns 是相对簇射轴到地时刻的首个 ZHAireS 输出标签，单位 ns，示例值仅用于演示。请在裁剪或对齐前读取。提供后固定窗口，窗外补零。省略时按核心时钟取整到 2 ns 网格，使用 t_peak_ns 指定脉冲在本地窗口的近似位置。
- arrival_ns 是物理峰时，可由独立到时模型传入。缺省预测器使用参考 Xmax 距离、连续方向、台站相对坐标、地面海拔 1300 m 和有效折射率预测。其他场址可显式传入到时。批量 predict_fixed_shower_points 支持两个参数分别传标量或逐站数组。直接用底层 WaveformInput 而不传 arrival_ns 时，t_peak_ns 解释为本地 2 ns 峰标签。
- 模板先在 0.5 ns 上按参考场归一，内部窗口长度为输出点数的四倍，峰放在约 1/8 处。实际峰时舍入到最近半纳秒边界，同距取较晚者。ZHAireS 电场由相邻矢势向前差分生成，对应时刻比标签晚半个 bin。由两时间轴的左边界差除以 0.5 得 i，输出第 j 个样本取 i+4j 至 i+4j+6，加权 [1,2,3,4,3,2,1]/16。分箱后不再归一。
- metadata 中 phase_index 为 (i+3) mod 4，fine_first_ns 为内部首标签。native_band、native_full_peak_uv_m、reference_to_full_ratio、fwhm_ns 对应分箱前，full_peak_uv_m 对应输出。实际 2 ns 带限峰请在输出上计算。原生场已知时直接调用 farsim_waveform.timebin.rebin_zhaires(samples, fine_ns, coarse_ns)，时间沿第零维，返回波形、相位。
- 执行 python verify_bundle.py、python check_waveform.py、python check_timebin.py 和 python run_rate.py configs/smoke.json 可验证安装。对照测试见独立报告。
