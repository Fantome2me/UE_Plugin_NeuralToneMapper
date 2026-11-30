# STATUS — 与 Unreal 内置色调映射器的一致性

> 这份文件写给"接着做这件事的人"。它记录**当前实测状态**、**已经排除掉的假设及其证据**、
> 以及**唯一还剩下的修复路径**。所有数字都来自固定机位截图，可复现方法在最后。

最后更新：1.1.70

---

## 1. 当前实测状态

工程：`E:\ConveyanceSpline\UE_ConveyanceSpline`（UE 5.8）。插件挂载在
`EPostProcessingPass::ReplacingTonemapper`。判定口径：插件开 vs 插件关，同机位、同曝光状态。

| 地图 | 整帧 | 暗部 | RMS | 色度 dR / dB | 结论 |
|---|---|---|---|---|---|
| `/Game/Underground/Maps/Main_Level` | **+0.004**（两次相同） | **+0.053…+0.063** | **0.249…0.251** | +0.003 / −0.008 | 达标 |
| `/Game/ThirdPerson/Lvl_ThirdPerson`（土地庙） | **−0.390**（两次相同） | **−0.507…−0.542** | **0.696…0.699** | +0.001 / −0.021 | **未达标** |

上面两组数字来自**同一批、每张图各两张重复**（`F2_*`，1.1.71 实测）：两张插件关、两张插件开。
同一配置的两次整帧读数在两张图上都**完全相同**（+0.004 / +0.004 与 −0.390 / −0.390），
对照的重复性底噪是 Main_Level 0.003 档 / RMS 0.102、土地庙 0.000 档 / RMS 0.189。

- 整帧 = `log2(mean(pluginY) / mean(ueY))`；暗部 = `ueY ∈ [0.0005, 0.01]` 上的 log 比值中位数；
  RMS = 每像素 `log2` 误差的均方根；色度 = 归一化到单位亮度的 r/g/b 份额。
- 土地庙两次独立进程相符到 **0.001 档**（`S2_p` / `S2_p2`）。
- 土地庙**只剩亮度与对比**：色度已对齐（dR +0.001 / dB −0.021），不是"死黑"，是整体暗 0.39 档。

---

## 2. 判据的可信度（先读这一节再读任何数字）

这个工程里最容易做错的事，是**把两次不同曝光状态的截图当成 A/B**。土地庙/主关卡的曝光会落在
两个相距约 0.5 档的簇里，跨簇比较会凭空造出同量级的"误差"。

实测的**同状态重复性**：

| 对照 | 整帧差 | RMS 差 |
|---|---|---|
| 插件关重复帧（Main_Level，3 张） | 0.001–0.002 档 | 0.084–0.108 |
| 插件开重复帧（Main_Level，2 张） | 0.002 档 | 0.003 |
| 插件开重复帧（土地庙，2 张） | **0.00001 档** | 0.003 |
| 插件关（土地庙，5 张） | 跨度 0.031 档 | — |

**规则**：任何小于 `0.03 档`（同状态散布的六倍余量）的差不要引用；每一批都要带一张同配置重复帧，
并把状态差打出来。`dev/cmp61_statecheck.py` 已强制这一项——超过 0.03 档就在行尾打
`<-- UNRELIABLE: cross-state pair`。

### 机位

每次快门**之前**重新应用记录位姿并读回校验（`verified 0.000`）。但读回只证明快门**发出**那一刻；
真正落盘在约 0.4 秒之后，中间仍可能被手碰。所以还要一个**几何判据**：把两帧的边缘位置二值化
（只留位置、丢幅度），在 ±12 px 内搜最佳重合位移；取景变了会体现为位移，色调变了不会。
位姿文件在 `_ntmo_ab/cam_<map>.txt`。

---

## 3. 已经修好的（按版本倒序，都带实测）

| 版本 | 问题 | 实测 |
|---|---|---|
| 1.1.60 | 参考 LUT 烘了插件的 `NTMO_ApplyCurvePower`（0.90），使参考在脚趾里比引擎亮最多 +0.76 档 | 整帧 +0.386 → +0.024，暗部 +0.67 → −0.06，RMS 0.731 → 0.332 |
| 1.1.61 | 亮度匹配是标量，修不了色相；解码器把色相整体转暖 | 色度 dR +0.081 → +0.003、dB −0.095 → −0.007（逐带 ≤0.012）；整帧/RMS 不动（该级构造上保亮度） |
| 1.1.61 | 参考的色相接上后继承了参考自己的饱和度不足 | `DecodeChromaCompensation` 0.05 → 0.25：饱和度 −5.2%/−7.4% → −1.0%/−3.3% |

关键机制：**成片 = 解码器 × 一个标量亮度增益，且该增益把解码器精确落在参考上**
（`r.NTMO.DebugView 6` 读数 −0.01 档，覆盖 99.7% 像素）。所以**任何在匹配之后残留的误差都是
参考的或输入的**，不是匹配链的。这条推理链是 1.1.60 修好的直接原因。

---

## 4. 已经排除的假设（每条都有证据）

| 假设 | 排除依据 |
|---|---|
| 参考 LUT 里烤了 0.90 脚趾幂 | 1.1.60 修掉 |
| `MatchReferenceContrast` 改了参考对比 | `ExactReference=1` 下被强制为 0，不进着色器 |
| 色相 / 饱和度 | 1.1.61 后逐带色度差 ≤0.012 |
| 色度补偿漏亮度 | `r.NTMO.DecodeChroma 0` 与默认**逐位相同** |
| 匹配没生效 | `r.NTMO.LumMatch 0` 比默认高 0.38 档，方向与匹配声称消掉的 0.375 一致 |
| bloom 比例 | 关掉 bloom：−0.448 / −0.608 / 1.407，**更差** |
| `ExpandGamut` | 同状态对照差 ≤0.01 档；公式门 `1−exp2(−4·LumaAP1²)` 在 LumaAP1≈0.03 时≈0.0025 |
| 33³ 参考 LUT 插值 | 换 64³ 只动 0.033 档（6%） |
| 输出传递函数用错（PQ / gamma） | 用 PQ 解码插件捕获会差 −9 档；用纯 2.2 则土地庙逐带变差 |
| `LocalExposureMGOffset` | 出货默认下**完全无效**（只在 `SelfCentred=0` 时被读） |
| 一个统一的 base 偏移能同时修两张图 | 偏移每 1 档使**两张图同向**下降约 0.29 档：归零土地庙需 −2.4（Main_Level 到 +0.20），归零 Main_Level 需 −0.37（土地庙到 −0.59）。无解 |
| 曝光状态漂移（土地庙） | 该图没有漂移：5 张插件关落在 0.1288–0.1316，6 张插件开落在 0.0948–0.1004，互不重叠 |
| 参考烘焙没有施加本项目的颜色分级 | `r.NTMO.Grading` 1 与 0 给出**完全相同**的数（土地庙 −0.390 / −0.391，Main_Level +0.004 / +0.004） |

---

## 5. 唯一还剩下的成因

引擎在 `PostProcessTonemap.usf:523` 对**场景项**乘一个逐像素 `LocalExposure`：

```glsl
FinalLinearColor = SceneColor.rgb * SceneColorTint
                 * (OneOverPreExposure * GlobalExposure * VignetteMask * LocalExposure);
FinalLinearColor += Bloom * (OneOverPreExposure * GlobalExposure * VignetteMask);   // bloom 不过 LE
```

这个值由引擎在自己的 pass 里、用一张 **bilateral grid**（`LumBilateralGrid`，见
`PostProcessHistogramCommon.ush:253/258/312`）算出来，直接塞进 tonemap pass 的参数结构。
插件在 `ReplacingTonemapper` 这个位置上**拿不到那张纹理**。

**这一级在土地庙上值 +0.4…+0.5 档**（八张插件关捕获分成两组、完全不重叠）：

| 工程 ini | meanY |
|---|---|
| `r.DefaultFeature.LocalExposure.*ContrastScale=0.8`（开） | 0.12879 / 0.12878 / 0.13164 / 0.13161 / 0.13164 |
| 同上改成 `1.0`（中性） | 0.09104 / 0.07638 / 0.09384 |

插件用自己的 1/8 分辨率 box blur 近似它，**符号是反的**，翻过来之后（`r.NTMO.LocalExposureStrength=-1`）
土地庙从 −0.390 回到 **−0.221**，但 Main_Level 从 +0.002 退到 +0.109。所以这个近似只能拿回一部分，
且不能被当成默认打开。

剩下的 0.22 档是 **base layer 的形态差**：bilateral grid 保边，box blur 不保边。

---

## 6. 闭合它的两条路

1. **在插件里重建一张 bilateral grid**：histogram（`PostProcessHistogramCommon.ush` 的
   `ComputeHistogramPositionFromLogLuminance`）+ 3D grid（`BILATERAL_GRID_DEPTH`）+ 双边上采样，
   再逐字照抄 `CalculateBaseLogLuminance` / `CalculateLogLocalExposure`（公式已在
   `NTMOLogBase.usf` 里对齐，缺的是网格本身）。
2. **拿到引擎那张 `LumBilateralGrid`**：它只出现在 `PostProcessing.cpp:1551` 的局部变量里，
   没有挂到 `FViewInfo` 上；除非换挂载点或改引擎，否则取不到。

两条都远超参数级改动。

---

## 7. 怎么复现

```
# 一个变体一个进程（HighResShot 每进程只认第一张）
_gh\run_111_one.ps1 -Plan _gh\plan_c74.txt
    plan 文件格式：  <tag> | <cvar>=<value>; <cvar>=<value>
                     <tag> | MAP /Game/ThirdPerson/Lvl_ThirdPerson; r.NTMO.Enable=1

# 分析（强制判状态）
python _gh\cmp61.py <unreal.png> <variant.png> ...
python _gh\chroma1.py <unreal.png> <plugin.png>     # 逐亮度带色度
python _gh\enc1.py <unreal.png> <plugin.png>        # 输出传递函数判别
```

`dev/` 里放的是同一批工具的副本（`cmp61_statecheck.py` / `chroma1.py` / `chroma2.py` / `enc1.py` /
`ntm111_one_settle45.py`）。

**注意**：`settle` 必须 ≥45 秒；每批必须带一张同配置重复帧；任何结论都要先过状态检查。

---

## 8. 撤回与更正记录

这个项目里有四次结论被自己的后续测量推翻。每一条都在 CHANGELOG 对应条目的标题上就地标注了
"已撤回，见 X"，以免被单独引用：

- 1.1.63 / 1.1.64：跨曝光状态比较，"+0.564 档"就是状态差 → 见 1.1.65
- 1.1.61 的"自居中灰让 Main_Level 变差（−0.090）"：同样是跨状态，那 −0.090 正是状态差 → 见 1.1.65
- 1.1.61–1.1.66 的"local exposure 让土地庙从 −0.434 到 −0.095"：那是三次捕获里最高的一次，
  不是这一级的效果 → 见 1.1.67
- 1.1.62 声称 `SelfCentred` 默认是 2：源码一直是 1 → 见 1.1.67

还有两处工具/流程层面的失误，一并记在这里：`cmp61.py` 的状态容差一开始是 0.15 档，太松，
放过了跨状态对（已收到 0.03）；判断机位时一开始只看日志里的读回值，而它只证明快门**发出**
那一刻（已补边缘位置几何判据）。

---

## 9. 结论：卡在哪一层，以及为什么不再往下调

**Main_Level 达标，土地庙未达标。** 土地庙的 −0.390 档可复现到 0.000 档、色度已对齐、成因定位到
单一一层，但**这一层在当前挂载点上无法闭合**：

- 引擎的 `LocalExposure` 是逐像素的，值来自 `LumBilateralGrid`（`PostProcessHistogramCommon.ush`
  的 `CalculateBaseLogLuminance` / `CalculateLogLocalExposure`）。
- 那张纹理只出现在 `PostProcessing.cpp:1551` 的局部变量里，随后直接进入 tonemap pass 的参数
  结构。它**没有挂在 `FViewInfo` 上**，所以挂在 `EPostProcessingPass::ReplacingTonemapper` 上的
  插件取不到。
- 插件能做的只有自己的 1/8 分辨率 box blur 近似。该近似**符号是反的**（翻过来能让土地庙
  从 −0.390 回到 −0.221），但翻符号要付 Main_Level 0.11 档；而且即使翻过来，剩下的 0.22 档
  是 base layer 的**形态差**（保边 vs 不保边），不是幅度差。
- 参数层面已经穷尽：符号（±1）、pivot（帧均值 / 引擎中灰 / 固定中灰）、偏移（0…+3）都测过，
  没有任何组合能同时改善两张图（偏移对两图同向作用约 −0.29 档/stop，无解）。

**所以这不是"再调一调"的问题**，而是要么在插件里重建 bilateral grid（histogram + 3D grid +
双边上采样），要么更换挂载点/改引擎以拿到那张纹理。两条都属于结构性改动。

在拿到其中之一之前，土地庙应被视为**已知限制**，而不是待调参数。
