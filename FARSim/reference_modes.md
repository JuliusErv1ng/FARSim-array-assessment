# FARSim 参考库选择和混合成分计算

2026-12-15 本地版本。基于 FARSim_shape_full.zip。未指定模式的高层 API、预测器、阵列驱动均沿用 Mixed。旧版低层 PipelineConfig 未指定模式时继续沿用宽带缓存。若需要三种带限参考场之一，请显式指定 reference_mode。

| 模式 | 参考场和 Xmax | 未指定粒子时的波形特征 |
|---|---|---|
| Iron | 铁核 | Iron |
| Proton | 质子 | Proton |
| Mixed | 铁核和质子分量等权平均 | Iron，延续历史设置 |

输入数据均来自 Layout2024June920、原生 0.5 ns、0.316 EeV、方位角 45°、种子 1 至 10。各天顶角先独立重定心并按四臂分解地磁和电荷过剩分量，再插值到原 Mixed 共用的 501 点径向网格。库覆盖 45° 到 89° 共 45 个整数天顶角。预测仍按原算法四舍五入选取天顶角库行。连续方位角、能量指数 1.035 和天线响应保持原设置。

## Python

使用前将 farsim_py/src 和 farsim_waveform_py/src 加入 PYTHONPATH。以下代码在包根目录运行。

```python
from farsim_waveform import FARSimAPI, FARSimAPIConfig, PrimaryParticle
api = FARSimAPI(FARSimAPIConfig(reference_mode="Proton"))
shower = PrimaryParticle(energy_eev=.5, theta_deg=72., phi_deg=90., particle="Proton")
field = api.waveform_at(shower, x_m=390., y_m=0.)
voltage = api.voltage_at(shower, x_m=390., y_m=0.)
print(field.result.metadata["reference_mode"], voltage.peak_voltage_uv)
```

FARSimWaveformPredictor(reference_mode="Iron", template="ring_blend_kernel_trace") 支持相同选择。API 默认电场步长 0.5 ns。低层预测器请显式指定所需模板。显式 particle 只决定波形特征，reference_mode 决定峰值场和 Xmax。允许交叉指定以做对照。对已知质量成分的样本，建议两者一致。不要给纯库模式同时指定 position_efield_cache。外部预计算触发库绕过场库选择。2 ns 的经验波形校正仍受 shape_model.md 中的铁核和角度条件限制。

## 阵列计算

在 FARSim 文件夹中操作。安装检查命令如下。

```sh
python verify_bundle.py
python check_reference.py
python run_rate.py configs/smoke_Iron.json
python run_rate.py configs/smoke_Proton.json
python run_rate.py configs/smoke.json
```

可用 python check_reference.py --full 遍历全部节点并检查三种孔径接口。每个作业使用独立的空输出目录，续算使用 --resume。配置 JSON 中的 driver_args.reference-mode 对应驱动 --reference-mode。以下三个输入均按一度积分单元的下边界 45 至 89 扫描，最后单元覆盖 89° 至 90°，模型只在 89° 求值。未修改原 gp80_rate.json 的 45 至 88 设置。

```sh
python run_rate.py configs/gp80_rate_Iron.json --check-only
python run_rate.py configs/gp80_rate_Proton.json --check-only
python run_rate.py configs/gp80_rate_Mixed.json --check-only
```

去掉 --check-only 后才进行扫描。每次实际运行会重新生成输入指纹，旧输出不与本次结果混用。分粒子作业可分别计算触发效率及事例率，再在相同积分网格上按质量比例相加。示例使用铁核占比 0.5。

```sh
python combine_rates.py outputs/gp80_rate_Iron/*.mat outputs/gp80_rate_Proton/*.mat weighted.mat --iron-fraction 0.5
python summarize_results.py weighted.mat
```

若 shell 不展开通配符，请用具体 MAT 路径。两组作业需使用同一程序目录、响应、布局、驱动参数和随机配置，并保留相应 run_inputs.json。合并输出包含 yita 和 trg_rate 的两种判据及积分坐标，使用与能量无关的常数铁核比例。Mixed 对单个参考场做触发计算，不能代替按成分加权的效率或事例率。已知粒子类型时的对照精度也不能直接套用到未知成分观测。
