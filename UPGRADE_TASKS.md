# UPGRADE_TASKS.md — 第二轮迭代任务（给 Codex / Claude Code）

> **状态：T1–T7 已全部完成入库（2026-06）**，结论见 README 与 `results/`。
> 本文件保留作过程档案；后续追加实验（基底约束、dt 扫描、Allen-Cahn、
> worms 营救）同样已完成。

前提：`diagnostics_v2.py` 已入库（含自验 smoke test，直接 `python diagnostics_v2.py`
可跑）。本清单按优先级排，每项带验收标准。完成一项跑一项，不要攒。

---

## T1. 用 DxAwareNCAv2 重跑 Phase 4 收敛（最高优先级）

旧结论（dx-aware slope = -0.61）已被判定为 v1 包装的 artifact，README 已标注
superseded。重跑要求：

- 用 `DxAwareNCAv2`，**residual_policy="freeze" 和 "drop" 各跑一遍**。
- 每个分辨率记录：naive / v2-freeze / v2-drop 三条 final & mean L2。
- 输出 `wrap.kernel_report` 到 results JSON——rel_residual 大的核是 dx-aware
  解读不可信的元凶，必须留档。
- 图：log-log 误差 vs dx，三条曲线 + 拟合斜率标注。
- **验收**：`results/phase4_v2_convergence.json` + 新图；README Phase 4 段落
  替换为 v2 结果。两种 residual policy 结论不一致时，如实写"residual-limited"。

## T2. 色散对比图（替换 rho_max 的正确姿势）

- 对最佳 learned checkpoint，调 `dispersion_comparison`：
  - steady state 用 `gray_scott_steady_states(F,k)` 的**非平凡解**（states[-1]，
    注意去重——求解器可能返回重复解，先 round 后 set 去重）。
  - `dt_frame` 从数据 HDF5 attrs 算：`dt * save_every`（物理帧间隔）。
    **这是最容易错的参数，错了整条曲线平移。**
- 图：rho_NCA(k) 与 g_true(k) 同轴 overlay，横轴波数，标出 >1 的失稳带。
- evaluate.py 的 von Neumann 输出加上非平凡态结果与 band_error 字段；
  rho_max 保留但降级为次要字段。
- **验收**：`docs/assets/dispersion_overlay.png` + README 用 band_error 而非
  rho_max 叙述稳定性。

## T3. worms 案件重审（pattern statistics）

- 对 gs_worms_learned 的长 rollout 终态帧，调 `pattern_statistics`
  （pred vs truth，各取最后 ~8 帧平均谱）。
- 判定规则（写进报告）：
  - wavelength_rel_err < 0.1 且 spectrum_corr > 0.9 → "轨迹解耦但统计正确"，
    这是比 L2 强得多的正面结论；
  - 否则 → 维持"该 regime 学习失败"的判定。
- gs_worms_fixed 不用救，它平凡态 ρ=1.76，已定性为训练失败案例，作为
  "诊断能识别坏模型"的反例展示反而有用。
- **验收**：`results/phase_worms_stats.json` + README worms 段落按判定规则改写。

## T4. 全面切换 spectral_error_v2

- evaluate.py 的谱误差全部换成 v2，报 weighted_mean（headline）/ median /
  masked_mean 三个值。
- Phase 1 表格重算重写（旧的 906/77 那张表删除，README 已不再引用）。
- **验收**：grep 不到对旧 `spectral_error` 的调用（diagnostics.py 里保留定义
  不动，只是不再被 evaluate 调）。

## T5. 文档补回收敛性陷阱说明

- 新建 `docs/convergence_protocol.md`，内容三段：
  1. 为什么 naive 换分辨率测 NCA 收敛是无意义的（stencil 无量纲，dx 烧进权重，
     扩散强度随 dx² 错位）；
  2. v1 整核定阶为什么会制造负斜率（混合核的 identity 分量被 ratio² 污染）；
  3. v2 分解-缩放-重组协议 + residual 两种 policy 的含义与局限。
- AGENTS.md 的 Convergence 条目指向该文档。
- **验收**：文档存在且 README layout 段已链接。

## T6. README 替换

- 用仓库根目录的 `README_v2.md` 草稿替换现 README（作者会再人工改写措辞）。
- T1-T4 跑完后把占位结论替换为实测数字。
- **验收**：README 头条是 spots 0.8% + 核未收敛到拉普拉斯两个发现；
  bash 命令在 Linux 下可直接复制执行。

## T7. 工程杂项（低优先级，攒着一次做）

- `tests/` 补三个最小测试：v2 ratio=1 invariant、spectral_v2 同场为零、
  核排布契约（perceive 输出通道 = channel*K+kernel）。能在 CPU 上 <30s 跑完。
- GitHub Actions：push 时跑上述测试 + 两个 smoke test。
- requirements.txt 锁主版本。
- docs/index.html（GitHub Pages）同步新结果，可后置。

---

## 禁改项（与 AGENTS.md 一致，重申）

- 三个 v1 内核文件的科学逻辑与接口；核排布约定。
- diagnostics_v2.py 的数学（smoke test 是契约：改了必须仍全过）。
- 评价指标仍然只许数值类。
