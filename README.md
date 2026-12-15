# FARSim 阵列特性评估

[下载 v1.2.0 完整运行包](https://github.com/JuliusErv1ng/FARSim-array-assessment/releases/download/v1.2.0/FARSim-array-assessment-v1.2.0.zip) · [发布记录与 SHA-256 校验](https://github.com/JuliusErv1ng/FARSim-array-assessment/releases/tag/v1.2.0) · [中文使用手册](FARSim/使用手册.txt)

仓库保存 Python 源码、配置和文档。运行所需的模型、通量和系统响应在完整运行包中。解压后进入 `FARSim` 目录，用 Python 3.11 或 3.12 执行

```sh
python -m pip install -r requirements.txt
python verify_bundle.py
python run_rate.py configs/smoke.json
```

## v1.2.0 计算加速

三个电场分量共用地面插值器，网格细化时可复用三角剖分。波形模板使用精确近邻搜索，遇到边界并列时回退到原算法。详见[加速说明与回归测试](FARSim/acceleration.md)。

已安装 v1.1.0 的用户可下载[增量补丁](https://github.com/JuliusErv1ng/FARSim-array-assessment/releases/download/v1.2.0/FARSim-update-v1.1.0-to-v1.2.0.zip)。将补丁中的 `FARSim` 目录合并到原安装副本，保留原模型和响应文件，执行 `python verify_bundle.py` 校验。升级后请使用新的输出目录。

在 Apple M2 Pro 单进程测试中，预热后每批 225 站电场预测从上一轮本地简化版的 3.44 秒降至 1.11 秒。三方向小规模 GP80 阵列扫描的驱动耗时从 v1.1.0 的 49.1 秒降至 28.5 秒。两次扫描短暂重叠，计时仅供参考。触发计数、效率和事例率数组逐项一致。全角度扫描的加速比尚未测量。

## 参考库

v1.2.0 提供 Iron、Proton、Mixed 三种模式，覆盖 45°–89° 共 45 个整数天顶角。参考库使用 Layout2024June920 原生 0.5 ns 模拟电场，振幅按 (E / 0.316 EeV)^1.035 缩放。高层接口默认 Mixed。已知初级粒子时可按粒子选库。

Mixed 对参考场和 Xmax 等权平均。估算混合成分的触发效率和事例率时，建议分别运行 Iron 和 Proton，再用 `combine_rates.py` 加权。详见[参考库配置与示例](FARSim/reference_modes.md)。

## 波形与适用范围

- [带限峰值与波形归一化](FARSim/waveform_changes.md)
- [2 ns 时间分箱](FARSim/timebin.md)
- [可选的 2 ns 波形修正及校准范围](FARSim/shape_model.md)

本轮原生 0.5 ns ZHAireS 配对测试固定天顶角 72°，包含 0.16 和 0.50 EeV、方位角 90° 和 270°、两种粒子，共 8 个簇射、64 个站位。保持粒子波形特征相同，从 Mixed 切换至已知粒子对应库后，50–200 MHz 电场峰值的站位绝对相对误差中位数从 8.29% 降至 3.35%，无噪声 ADC 输入电压从 7.36% 降至 2.70%。改善主要来自铁核。质子电压误差基本持平，L1 判错站位总数仍为 4。全部天顶角通过程序检查，以上精度仅适用于该测试样本。
