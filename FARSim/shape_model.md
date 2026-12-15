# 2 ns 波形对照版（2026-12-15）

在时间分箱修正版上新增两个可选模板。默认 ring_blend_kernel_trace 保持原行为。仅对 68°–76° 铁核、50–200 MHz 参考峰、2 ns 输出和可用参考角启用。校准数据来自 70°–74°，其余天顶角为外推测试。当前配置面向 1300 m 场址，其他场址应重新检验。切换模板前查看验证报告，两个候选模式均未设为默认。

```python
import numpy as np
from farsim_waveform import FARSimAPI, FARSimAPIConfig, PrimaryParticle
config = FARSimAPIConfig(waveform_template='ring_shape_kernel_trace',
                         t_axis_ns=2.*np.arange(1024)-250.)
api = FARSimAPI(config)
primary = PrimaryParticle(.316, 72., 100.)
station = dict(x_m=0., y_m=0., first_bin_center_ns=-235.)
result = api.waveform_at(primary, **station)
print(result.result.metadata)
voltage = api.voltage_at(primary, **station)
```

- ring_phase_kernel_trace 只修正几何到时。相对半径 r 为离轴角除以经验参考角。根据 30–190 MHz 互相关的时间差拟合连续分段函数，再按上一版的时钟约定量化峰时。r 从 2 到 2.2 线性减弱，外侧保持原样。用户显式提供的 arrival_ns 有优先权。没有几何信息的底层输入不作到时修正。
- ring_shape_kernel_trace 还会在 0.5 ns 内部网格上对模板应用平滑复频响。按 r 插值对数幅度与相位，在直流及 260 MHz 处回到单位响应。r 从 1.9 到 2 线性减弱。用原 FARSim 预测的带限场归一，再执行 2 ns 分箱，不对输出补偿增益。该频响由 2 ns 数据估计，不能解释成独立测得的原生 0.5 ns 辐射谱。
- profile.json 存放参数。metadata 的 profile_radius 为 −1 表示不在适用范围，time_shift_ns 是量化前的修正量。相位仍由原始 first_bin_center_ns 和修正后的到时决定。仅输入局部时间轴时的行为见 timebin.md。
- 在包根目录运行 python verify_bundle.py、python check_shape.py 和 python check_timebin.py。增量包基于 FARSim_2ns_full.zip，按目录覆盖一份副本即可。模型未改变默认阵列扫描、三分量峰矢量或 RF 链。
