# AI3603 · Minecraft 生存一天

**大作业 2，路线 4，阶段 A**　真实环境采集已完成。B 可用 **7,005 条宏动作示范**训练视觉控制器，C 可用 **502 条技能选择**训练规划器，D 可复用在线编码、三项基线和配对结果。

[接口与调用示例](docs/接口.md) · [环境配置与复采](docs/环境配置.md) · [路线 4 原计划](docs/路线4-Minecraft分层生存策略方案.md) · [一页报告](report/stage-a.pdf) · [同图结果 CSV](runs/paired_v2/paired.csv)

## 从这里开始

在仓库根目录执行。只读数据需要 Python 3 和 NumPy。游戏复采另需 Linux x86_64、Python 3.8、Java 8 和课程单独分发的 MineRL wheel，详见[环境配置](docs/环境配置.md)。

```bash
python -m pip install numpy
python -m mc_rl.stage_a
```

```python
from mc_rl.stage_a import load_actions, load_choices

obs, actions, skill_ids, groups = load_actions("train")   # B
x, feasible, targets, weights = load_choices("train")     # C
print(obs["pov"].shape, obs["vec"].shape, obs["mask"].shape)
# (6631, 64, 64, 3) (6631, 67) (6631, 33)
print(x.shape, feasible.shape)                            # (470, 81) (470, 4)
```

切换到 `"val"` 即可读取验证集。D 调用 [action_input 和 planner_input](mc_rl/stage_a.py) 复用相同编码。**高层技能 ID 与课程任务 ID 不通用**，请通过技能名转换。详见[输入、标签、掩码、终止条件和联调示例](docs/接口.md)。

## 唯一训练入口

只读 [runs/route4_extended/](runs/route4_extended/) 下的四个分集文件。它们已合并同图批次和扩采批次。再次拼接 `paired_v2` 或 `raw` 会重复计数。

| 交付 | 训练 | 验证 | 合计 | 分布 |
|---|---:|---:|---:|---|
| [actions_train.npz](runs/route4_extended/actions_train.npz) / [actions_val.npz](runs/route4_extended/actions_val.npz) | 6,631 | 374 | 7,005 | 采木 5,004，庇护 2,001 |
| [choices_train.jsonl](runs/route4_extended/choices_train.jsonl) / [choices_val.jsonl](runs/route4_extended/choices_val.jsonl) | 470 | 32 | 502 | 采木 296，工作台 92，木镐 86，庇护 28 |

- 地图按 `seed % 20 == 1` 留出验证。两个数据流沿用相同划分，官方十张地图仅用于评测。验证集有 2 条高层庇护选择，单类结果需附样本数。
- [动作清单](runs/route4_extended/action_episodes.jsonl) 记录 313 局，[规划清单](runs/route4_extended/choice_episodes.jsonl) 记录 122 局。其中 93 条规划轨迹在安全停留后提前结束。它们保留决策标签，不用于统计整日生存率。
- [动作进度](runs/route4_extended/actions_progress.json) 和 [规划进度](runs/route4_extended/choices_progress.json) 均为 `complete=true`。配对和扩采的逐局文件分别位于各自的 `raw/`。第一版只保留[对照指标](runs/a1_reference/)，原始画面已清理。

## 实验结果

### 三项基线

三种智能体均使用标准观测，在相同的 10 个官方种子上评测，每局上限 24,000 刻，按[课程判定](survive_day/scoring.py)至少存活 23,800 步且局末仍存活才算完成。

| 智能体与原始结果 | 生存步数中位数 | 完成一天 |
|---|---:|---:|
| [空动作](results/baselines/noop.json) | 17,168 | 1/10 |
| [白天脚本](results/baselines/daytime.json) | 18,090.5 | 1/10 |
| [随机合法宏动作](results/baselines/random_macro.json) | 23,998.5 | 7/10 |

### 两版专家的同图比较

| 成功条件 | A1 | A2 |
|---|---:|---:|
| 1,200 刻内取得第一根原木 | 21/28 | 25/28 |
| 取得 3 根原木 | 24/28 | 24/28 |
| 取得 3 根原木且局末存活 | 24/28 | 23/28 |
| 封顶后停留 400 刻且局末存活 | 9/14 | 14/14 |
| 12,600 刻内封顶 | 17/20 | 19/20 |
| 存活一天 | 19/20 | 19/20 |

A2 改进了水中脱险、庇护选址、封顶重试和采木受阻后的转向。庇护安全停留提高 35.7 个百分点，整日生存持平。两版专家使用训练端特权观测和非官方地图，结果不能作为学生成绩。

[同图展示页](runs/paired_v2/comparison.html) 下载后在浏览器打开。共完成 78 局 A2 复采，其中 62 组满足配对条件，另 2 局对应第一版截断、14 局为补采。[统计 JSON](runs/paired_v2/comparison.json) 和 [逐图 CSV](runs/paired_v2/paired.csv) 提供核对明细。[报告源文件](report/stage-a.tex) 可用 XeLaTeX 编译。

## 代码和分工

| 使用者 | 接口与下一步 |
|---|---|
| A 环境与示范 | [白天脚本](mc_rl/agents.py)、[技能定义](mc_rl/hierarchy.py)、[第一版专家](mc_rl/expert.py)、[第二版专家](mc_rl/expert_v2.py)、[复采](scripts/recollect.py)、[对照分析](scripts/compare_paired.py)、[扩采](scripts/extend_route4.py) |
| B 底层执行 | 补齐 [bc_step](mc_rl/imitation.py)，用动作示范训练 BC，再做 DAgger。冻结执行器后采集独立技能尝试 attempts.jsonl |
| C 高层规划 | 用 choices 训练四分类规划器。收到 B 的独立尝试后再训练评估网络 |
| D 集成评测 | 复用 [MacroAgent](mc_rl/agents.py) 和 [提交模板](submission_template.py)，接入模型后进行无特权闭环评测 |

本包交付 A 阶段的专家数据和代码。学生模型权重、执行器尝试记录、最终 submission.py 和完整课程提交包由后续阶段生成。全组学生在线交互共用 100,000 决策步或 100 局的上限，任一先到即停止。纯专家示范和基线另计。保留 `survive_day/` 和 `mc_rl/tasks.py` 的课程实现。

## 路线与来源

[路线 4 计划 Markdown](docs/路线4-Minecraft分层生存策略方案.md) 保留四阶段分工、预算、模型与评测设计。文中的文件名和样本量属于设计计划，实际交付以本页与[接口约定](docs/接口.md)为准。

![路线 4 分层学习和正式推理流程](docs/route4-architecture.png)

[矢量架构图](docs/route4-architecture.svg) · [课程框架 v1.2.0](https://github.com/SeasonMist/Homework2-MC/tree/3add573f62ec1aad576012ef38c02cc73bac0edb) · [上游许可](LICENSE) · [文件校验清单](SHA256SUMS)
