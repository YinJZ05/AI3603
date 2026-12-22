# AI3603 阶段 B 使用说明

本目录按 YinJZ05/AI3603 的 main 分支组织。完整目录可直接运行。StageB.zip 是增量包，须合入原仓库。已有修改时先对比 mc_rl/imitation.py 的 bc_step 和 mc_rl/task_env.py 的 step_observer 两处，再合并。其余 B 文件均为新增。未修改 survive_day 或 mc_rl/tasks.py。

## 最新实测 · 两轮脱困和采木优化

下载 results/stage_b/compare.html 后用浏览器打开。每张地图有改进前、第一轮、第二轮三次真实回放，按游戏刻同步。每次只跑一局，出生坐标有差异，不能据此估计其他地图上的成功率。测试到有效封顶或采集上限即停，未验证整日存活。所有版本均使用同一份 revised/skills.pt，变化来自执行规则。推理请用 SkillPolicy.choose，每次新尝试从 tries=0 开始，之后每执行一个宏动作加一。单独调用 logits 不含恢复和对准规则。

第一轮按移动后的水平位移判定受阻，限制连续转向、跳跃及无进展挥击，尝试清障、后退和换向。第二轮还从标准 RGB 画面检测树皮颜色和竖向分布，修正左右朝向和俯仰。若持续对准仍无收获就暂时离开目标。这是针对树皮外观的启发式规则，光照、泥土和不同树种可能引起误判。低氧时优先游动。

| 地图及版本 | 按时成功 / 完整采木尝试 | 累计原木 | 最长连续转向 | 最长连跳 | 放工作台 / 木镐 / 封顶刻 |
|---|---:|---:|---:|---:|---|
| 2000 初始 | 0/8 | 0 | 1429 | 5 | — / — / 12488 |
| 2000 第一轮 | 3/3 | 3 | 2 | 5 | 712 / 752 / 968 |
| 2000 第二轮 | 3/3 | 3 | 5 | 1 | 1992 / 2032 / 2208 |
| 2001 初始 | 0/2 | 0 | 3 | 81 | — / — / — |
| 2001 第一轮 | 1/3 | 2 | 2 | 2 | — / — / — |
| 2001 第二轮 | 3/4 | 3 | 5 | 5 | 2272 / 2312 / 3040 |

转向包含左右及大小角度，在方向切换时仍连续计数。初始地图 2000 同向大幅右转最长 311 次。每次采木要在 1200 刻内新增原木才算成功。第一轮地图 2001 首根在 1216 刻入包，计入库存但按超时结算。初始和第一轮地图 2001 最后一次采集截断均已从分母剔除。第二轮在 2000 上比第一轮慢，两张地图均达成工具和庇护。

复测命令与下文相同，分别设置 1500 和 250 步上限。第一轮代码见 747ab92，初始版本见 2b4358f。两轮数据保存在 results/stage_b/recovery1 和 recovery2。python -m scripts.compare_recovery 可从已保存的 NPZ 和尝试记录重新构建对照页，无须运行游戏。执行 python -m unittest scripts.test_recovery scripts.test_skills 可检查规则和接口。当前本机 dev 总账为 2401 步、7 个局次额度、25104 游戏刻和 36 次技能调用，含首次启动失败的预扣。仅用于开发。

## 早期基线 · MineRL 真实学生回放

下载 results/stage_b 下的 student_2000.html 和 student_2001.html，用浏览器打开。两局均由新版权重 runs/b/revised/skills.pt 和 B 的固定开发调度器实际控制，未接入 C、D 或专家接管。每个宏动作结束记录一次，播放帧率与游戏时间不同。可点击各段跳转。results/stage_b/attempts_dev.jsonl 仅用于诊断，不能训练。

- 2000 号地图上，8 次采木超时，原木为 0。第一次庇护超时，第二次在 12488 刻消耗泥土并触发课程 shelter 事件，提前 112 刻封顶。按采集规则随即停止。最后 15 帧可见移动、挖掘与放置。
- 2001 号地图上，2 次采木超时。第三次在 250 步采集上限处截断，不计成败。未进入庇护阶段。
- 在地图 2000 的 9592 至 12080 刻，连续 311 次大幅右转，水平位置不变。地图 2001 的 2832 至 3480 刻，连续 81 次跳跃前进，水平位置不变。下一步可对重复转向和受阻移动分别触发恢复，再用相同地图对照。
- 真实开发总账累计 1709 次宏决策、15968 游戏刻、13 次技能调用、3 个局次额度，含一次因缺少 xrandr 在进入世界前失败的预扣。两局均为开发截段，不代表整日生存。跨机器续跑需同步总账。

本次使用 WSL Ubuntu 24.04、Python 3.8.20、OpenJDK 8、Xvfb、x11-xserver-utils、MineRL 0.4.4 和 PyTorch 2.4.1+cpu。复现时按 docs/环境配置.md 安装，进入环境后运行以下命令。重新运行会消耗开发额度。

```bash
source scripts/game_env.sh
xvfb-run -a python -m scripts.collect_attempts --dev --seed 2000 --steps 1500 --replay
xvfb-run -a python -m scripts.collect_attempts --dev --seed 2001 --steps 250 --replay
# 用每次运行打印出的路径替换 RUN_DIR
python -m scripts.student_review RUN_DIR
```

## 两轮迭代和真实画面对照

当前使用 runs/b/revised/skills.pt。采木采用第二轮模型，庇护沿用上一版双模型。请通过 SkillPolicy 加载。第一轮对参数做指数滑动平均，第二轮对采木训练集额外做水平镜像，同时变换方向、相对角度、合法掩码和动作。两次均为离线 BC 实验，未进行真实 DAgger。

| 版本 | 采木 | 庇护 | 合计 |
|---|---:|---:|---:|
| 迭代前组合 | 62/128 | 177/246 | 239/374 |
| 第一轮单模型 | 63/128 | 151/246 | 214/374 |
| 第二轮单模型 | 81/128 | 141/246 | 222/374 |
| 第二轮采木搭配原庇护 | 81/128 | 177/246 | 258/374 |

下载并在浏览器打开 runs/b/review.html，可逐帧查看 A 组在真实 Minecraft 中采集的验证示范。场景由专家控制，学生只预测动作。转向四类合计答对 19/77，挥击 32/40。地图 1021 庇护局 65 开局就有误挖预测。验证集用于选模，不能把这些指标当作真实游戏成功率。

在仓库根目录复现两轮并导出对照页。已有权重时只需运行最后两条。

```bash
python -m scripts.train_skills --out runs/b/r1 --epochs 15 --arch skill_v2 --lr .001 --balance .42 --augment --ema --seed 42
python -m scripts.train_skills --out runs/b/r2 --epochs 14 --arch skill_v2 --lr .0008 --balance .32 --augment --ema --mirror --seed 42
python -m scripts.freeze_skills
python -m scripts.compare_skills
python -m scripts.review_skills
```

在已配置课程 wheel 的机器上录制真实学生开发局，计入 dev 总账。回放在 runs/b/dev 下对应运行目录中的 student_2000.html。录制按宏动作边界采样，遇紧急状态、封顶或达到限额会停止，不代表整日生存。

```bash
source scripts/game_env.sh
xvfb-run -a python -m scripts.collect_attempts --dev --seed 2000 --episodes 1 --replay
```

## 上一版组合

通过 SkillPolicy 加载 runs/b/selected/skills.pt。采木使用 v2，庇护对 v2 和 v3 的 logits 取平均。两者均以相同的 6631 条训练数据学习。v2 用总体与稀有类准确率之和选轮次，v3 加入随机平移、亮度变化，按总体准确率选轮次。二者共享结构，参数独立。只用 load_checkpoint 返回的主网络会漏掉庇护辅助网络。

| 验证动作匹配 | 初版 | v2 | v3 | 当前组合 |
|---|---:|---:|---:|---:|
| 采木 | 53/128 | 62/128 | 54/128 | 62/128 |
| 庇护 | 132/246 | 152/246 | 163/246 | 177/246 |
| 合计 | 49.47% | 57.22% | 58.02% | 63.90% |

验证集参与了模型和组合选择。地图 1121 占 183/374，转向四类只答对 16/77。另试过组归一化，验证准确率 53.48%，未纳入组合。尚未在独立测试集或真实游戏中确认改进。按地图和动作的计数见 runs/b/comparison.json，每对数字为答对数和样本数。

复现实验可在干净副本中执行以下命令。前两条会覆盖对应目录的已有训练结果。只复核交付权重请直接运行最后一行。

```bash
python -m scripts.train_skills --out runs/b/v2 --epochs 24 --arch skill_v2 --lr .001 --balance .15
python -m scripts.train_skills --out runs/b/v3 --epochs 18 --arch skill_v2 --lr .0007 --balance .1 --augment
python -m scripts.freeze_skills
python -m scripts.compare_skills
```

## 初版结果

本次只训练了纯 BC，使用 A 的 route4_extended 两份 actions 分集，未重复拼接 raw 和 paired_v2。CPU、PyTorch 2.9.1、随机种子 0、Adam、学习率 0.0003、批量 128、类别权重与频率平方根成反比、梯度范数上限 1。输入为 64×64 RGB、67 维目标条件向量和 33 维合法动作掩码。训练 6631 条，按地图留出 374 条。20 轮中按仓库的总体与稀有动作准确率之和选第 10 轮。

| 验证动作 | 匹配数 | 匹配率 |
|---|---:|---:|
| 采木 | 53 / 128 | 41.41% |
| 庇护 | 132 / 246 | 53.66% |
| 合计 | 185 / 374 | 49.47% |

这些是用于选模的验证集指标。稀有动作准确率仅 20%，尚无真实学生尝试结果，不能推断生存率或技能成功率。runs/b/bc 内 skills.pt 为可加载快照，config.json 记录动作顺序等参数，history.json 和 curve.png 为训练记录，validation.json 为分技能指标。模拟结果未混入。

## 本地检查与复训

在根目录执行，需 NumPy 和 PyTorch。复训示例输出到独立目录，保留交付快照。

```bash
python -m scripts.test_skills
python -m scripts.collect_attempts --mock --steps 350
python -m scripts.train_skills --epochs 20 --out runs/b/retrain
```

## 真实环境交互

按 docs/环境配置.md 准备课程专用 MineRL wheel、Linux x86_64、Python 3.8、Java 8。先核对全组已有交互。本目录从空账本开始，所有进程必须共用同一本地 runs/b/budget.sqlite，不要在多台机器各开一份。总账依次记录阶段、宏决策数、局数、游戏刻和高层启动数。训练阶段分配 10000/20、60000/52、30000/28（地形复测从技能尝试累计调入 8 局，决策步不变），派发前预扣，崩溃不退回预扣额度。模拟环境只写 runs/b_mock。

```bash
source scripts/game_env.sh
xvfb-run -a python -m scripts.skill_dagger --round 1
xvfb-run -a python -m scripts.skill_dagger --round 2
for model in revised dagger1 dagger2; do
  xvfb-run -a python -m scripts.collect_attempts --dev --seed 2000 --episodes 6 --weights runs/b/$model/skills.pt
done
```

DAgger 单网络从 v2 热启动。两轮按 0.5、0.25 概率执行专家动作，所有访问状态由 ExpertV2 标注。每轮最多 10 局或 5000 步，按技能时限提前结束。已有 labels.npz 时复用再训练，异常退出后先检查已保存的部分数据。开发集用相同地图，关闭随机探索，比较采木和及时封顶的分子与分母。开发运行只覆盖技能尝试，封顶或出现紧急危险即停。选定版本后再执行下列命令。示例用 revised，替换为实际选定目录。

```bash
xvfb-run -a python -m scripts.collect_attempts --weights runs/b/revised/skills.pt --seed 1100 --episodes 60
```

## 交给 C

读取 runs/b/attempts/<run_id>/attempts.jsonl。仅用 source=student 且 valid=true 的同一 controller_version，按 split 分开。每行 features 为 A 的 planner_input 产生的 81 维启动特征，另配实际 goal 和 H。expert_goal 是公开状态规则的偏好，selection_probability 是实际选择概率。可行集合内以 80% 选首选，20% 均匀选其他项，只有一项时概率为 1。生命不超过 8 或饥饿不超过 5 时只考虑庇护，生命不超过 4 或氧气低于 30 时停止采集。

success 与 risk 为二元标签。仅在成功时使用 elapsed/H 做耗时监督。风险包含死亡、相对启动生命下降至少 4、氧气低于 30 或生命不超过 4。每次底层 step 回传时检查，重复的 8 刻内部不可见。宏动作完整执行后检查时限，实际 elapsed 可能超过 H，超时完成不计成功。cut_short、crash、残留 pending.json 均不可用于训练。正式采集使用单环境，按局显式重置。若同时运行多个进程，使用不同种子段。不要把开发集、模拟数据、DAgger 标签合入尝试表。

## 交给 D

```python
from mc_rl.skill_policy import SkillPolicy, Shaft, achieved
policy = SkillPolicy("runs/b/revised/skills.pt")
shaft = Shaft()  # 每局新建，技能切换时保留
# 在宏动作边界调用，state 来自 snapshot(observation, memory)
macro = policy.choose(observation, state, goal, tries)
```

goal 取 wood、table、pickaxe、shelter。tries 从 0 开始，每执行一个宏加 1，换技能清零。返回宏名称，None 表示当前配方动作非法，交回调度。用 MacroAgent 展开动作，D 负责逐刻中断和跨局清空。每个实际执行的宏结束后调用 shaft.update(prev, macro, state) 得到 sealed。用 achieved(goal, start, state, sealed, table_placed) 核对达成，table_placed 仅在本次 place_table 确认工作台消耗后为真。另检查存活和 H。采木以本次新增一根原木为准。冻结时保留同一代码和权重，使用 policy.version 核对 C 的数据版本。

## 井位试挖与提前结束扫描

首次 dig_down 会永久锁定计分井口，水平偏移超过 1.5 格不能计入井深。无木镐时先停稳并看向脚下，对不确定的地面用 chop 试挖，未下降时标记位置并换址。有木镐时先装备。锁定后只尝试局部调整，持续失败则停止空挖并蹲守。评分器保持原样。软地面颜色和树干树冠组合均为启发式估计，可能受照明和遮挡影响。

运行 python -m unittest scripts.test_recovery scripts.test_skills 检查原有轨迹帧与模拟状态。此次只做离线验证，没有新增开发局。历史 terrain/round2 录像对应 c1cd765，不能用作新版实测成绩。

## 专家采木辅助模型与紧急庇护

按路线 4 第 44 行，wood 单次技能以新增至少 1 根原木为成功。若下一目标仍为采木，WoodFocus 在同一位置上下寻找相邻原木，最多 12 个宏动作。受伤、缺氧或切换技能时放弃追踪。独立课程 wood 任务仍按原有 1、3、5 根里程碑计分。

运行 python -m scripts.train_tree 从 route4_extended 的采木示范训练 RGB 六分类器。部署时同时保留 runs/b/tree/tree.pt 和原有技能权重。模型学习专家动作，不提供树木框标注。64 张训练地图 4876 帧、3 张选模地图 128 帧，最佳轮次 10，平均类别召回 50.6%。置信度至少 0.8 且非 defer 的 19 帧中 17 帧匹配专家类别，详见 runs/b/tree/metrics.json。这个子集不能代表整局成功率。

ThreatWatch 根据颜色布局和连续帧位置变化预警疑似僵尸及苦力怕，存在误报与漏报。小型苦力怕单帧规则参考 probe/latest 的 2009 失败帧调整，5728 刻触发为回归检查，不能证明能躲开爆炸。该录像未用于模型训练。

scripts.collect_attempts 在连续 3 次采木失败、采木中 240 刻内两次掉血或生命值降到 10 及以下时锁定庇护。保留低血量等安全中止条件。运行 python -m unittest scripts.test_recovery scripts.test_skills 复查。此次未新增游戏局。
