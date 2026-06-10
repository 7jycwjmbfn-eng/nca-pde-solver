# CLAUDE.md — NCA-as-PDE-Solver 工作指令（给 Claude Code）

你在作者本地的 git 仓库里工作。先读完本文件，再读 `AGENTS.md`（契约真相源）
和 `UPGRADE_TASKS.md`（当前任务书），然后开工。

---

## 这个项目在干什么（别让先验带偏）

训练 NCA 复现反应-扩散 PDE 的解，**然后把训好的 NCA 当成一个数值离散格式来
审计**——它逼近了什么算子、稳不稳、收不收敛、误差谱在哪。

你见过的 NCA 几乎都是"生成/长图案/自愈"。**本项目不是。** 评价永远是数值类
（相对 L2、谱误差、算子保真、收敛阶、稳定性谱），**绝不引入任何视觉/生成质量
指标**。试金石：你写的评价代码若在问"像不像、好不好看"，就是跑偏了；它该问
"差多少、几阶、稳不稳"。

完整契约（核排布约定、circular padding、零初始化、细网格降采样、rollout 三件套
等不可破的红线）见 `AGENTS.md`。本文件不重复，只补增量。

---

## 仓库当前状态（你接手的起点）

**已完成且经过评审**：
- 三个内核 `solvers.py` / `nca_model.py` / `diagnostics.py`——人工编写，红线守住，
  **科学逻辑与接口禁改**。
- 周边 `data/generate.py`、`train.py`、`evaluate.py`、`viz.py`、`experiments/`——
  上一轮由代理写成，首轮 Phase 0/1/4/5 已跑过，结果在 `results/` 和 `docs/assets/`。
- `diagnostics_v2.py`——本轮新入库的修正模块，自带 smoke test
  （`python diagnostics_v2.py` 应全过），修正了首轮的三个**结果解读陷阱**。

**已被判定 superseded（不要再引用旧数字）**：
- Phase 4 的 dx-aware 斜率 −0.61 → v1 整核定阶的 artifact，待 v2 重跑。
- Phase 1 的谱误差数值（906/77…）→ v1 指标被近零频段绑架，待 v2 重算。
- 把单个 `rho_max` 当质量分 → 误用，待换成色散对比。

**你的任务**：`UPGRADE_TASKS.md` 的 T1–T7，按优先级，带验收标准。

---

## 你相对聊天环境的关键优势：能真跑

作者有 RTX 4080（CUDA 可用）。你在本地，**该真的执行实验，不只是写代码**：
- T1（v2 协议重跑 Phase 4 收敛）是最高优先级，跑出真数字才能回答"NCA 到底收不
  收敛"。`--device cuda` 真训真评。
- 训练遵循 `train.py` 既有 CLI；rollout 必须带 `--clip-grad-norm` 和 `--k-max`
  上限（NCA 发散头号原因，见 AGENTS.md）。
- 大产物（数据、checkpoint、图）一律落 `outputs/`，**不要提交进 git**
  （`.gitignore` 已覆盖；新增产物目录也照此处理）。

---

## git 工作流

- **小步提交**：一个 task 一个（或几个）语义清晰的 commit，不要攒成一坨大提交。
- commit message 写清楚改了什么、为什么；涉及 superseded 结论的，注明替换了哪个。
- 每完成一个 task：先满足它的**验收标准**（产出指定的 json/图/README 段落），
  本地跑通相关 smoke test / 实验，再提交。
- 不确定要改内核契约时——**停下来问作者**，不要自作主张改 `solvers.py` /
  `nca_model.py` / `diagnostics.py` 的科学逻辑或核排布。

---

## 禁改项（与 AGENTS.md 一致，重申）

1. 三个 v1 内核的科学逻辑与公开接口；核排布约定 `channel*K + kernel_idx`。
2. `diagnostics_v2.py` 的数学——它的 smoke test 是契约，改完必须仍全过。
3. NCA padding 恒 circular；update MLP 末层零初始化；评价指标只许数值类；
   真值细网格求解后降采样；rollout 训练三件套（随机 K + 梯度裁剪 + state pool）；
   收敛测试走 dx-aware 协议（现在用 `DxAwareNCAv2`）。

---

## 建议第一步

1. `python diagnostics_v2.py` 确认环境 OK（smoke test 全过）。
2. 读 `UPGRADE_TASKS.md`，从 **T1** 起。T1 跑完拿到 v2 收敛斜率后，把
   `results/phase4_v2_convergence.json` 和新图就位，更新 README 的 Phase 4 段，
   提交——这是本轮最有信息量的一步，正负斜率都是可写进报告的结论。
