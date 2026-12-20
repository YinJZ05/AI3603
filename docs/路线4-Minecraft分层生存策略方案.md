# Minecraft 生存一天｜分层模仿学习与技能可行性评估

**路线 4 · 自定义策略**　高层规划器学习专家在当前状态下倾向选择的技能，技能评估网络预测本组执行器完成该技能的概率、成功耗时与风险。两个模型并行打分，选择器按物资、时间和安全约束确定目标，底层执行器将目标转换为 Minecraft 动作。

**研究问题**　固定底层执行器后，在专家偏好之外加入学生实际能力估计，能否减少无效采集与庇护超时，同时维持工作台和木镐的达成率？主要对照为同一执行器下的规则调度、仅高层模仿、仅技能评估和完整方案。

![四个实施阶段、三类训练数据及正式推理流程](route4-architecture.png)

[矢量架构图](route4-architecture.svg) · [高清架构图](route4-architecture.png)

## 1. 课程要求与适用边界

**合规结论**　按 2026 年 12 月 17 日核对的 Lab2 课件（20261124-李毅恒-大作业2介绍.pptx，见课程平台）、[课程作业说明][spec] 和 [v1.2.0 版本记录][changes]，以下自研、自训方案符合路线 4 的方法与接口要求。合规判断针对方案设计，运行结果、预算和最终提交包仍须在实施时核验。

| 核对项 | 课程依据 | 本方案的执行方式 |
|---|---|---|
| 方法自由度 | PPT 第 2、6、7 页，仓库第 3 章、第 5.3 节 | 可自定义模型和策略。公共必做为 `DaytimeScript.choose`。为复用 BC 和采集整局专家示范，本方案另补 `bc_step` 与 `Expert.survival_strategy`。无需实现 PPO、GAE 或自创任务 |
| 观测与接口 | PPT 第 8、9 页，仓库第 5、7 章 | 特权方块、实体和准星仅供训练专家生成标签。学生只读标准观测、局内记忆、`action_space` 与 `action_repeat`。不读取种子、环境奖励或底层任务对象，不自行调用环境 `step/reset` |
| 训练规模 | 仓库第 7 章 | 策略训练共用 100000 个决策步或 100 局的上限，先到即停。纯示范、三基线及消融评测另报规模。所有产生学生训练数据的交互计入预算 |
| 原创性 | PPT 第 9 页，仓库第 7、8 章 | 保留 `survive_day/`、`mc_rl/tasks.py` 原样。基于课程框架独立编写新增代码。外部论文用于设计和比较，正式提交仅用本组训练的权重。公开下载不等于课程明确授权直接提交 |
| 评分与证据 | PPT 第 5、8–10 页 | 固定 10 个种子复跑，生存、技能、课堂展示参考权重 40%、40%、20%。提交三基线、消融、训练看板、回放、报告和 PPT。任务内奖励分不直接折算最终成绩 |

**评测环境。** [世界生成代码][env] 使用 Minecraft 默认世界生成器，清晨开始、初始晴朗、时间流逝、允许生物生成。出生区域没有预置资源保证。正式评测每局上限 24000 刻，[判定函数][scoring] 要求至少 23800 步且角色仍存活。[任务定义][tasks] 将第 12600 刻作为及时封顶截止点，晚于该时刻仍应优先生存。PPT 第 9 页写个人提交，更新后的仓库第 5.1 节写每组一份，本文按后者组织 `组长学号.zip`。

## 2. 四阶段实施与交接

| 阶段 | 负责人 | 主要工作 | 交付与验收 |
|---|---|---|---|
| 1 · 环境和专家数据 | A | 配置真实环境、完成白天脚本及三基线，编写整局专家与分层记录器 | 动作示范、规划标签、技能定义、三份基线 JSON。每条标签可追溯至对应状态与局次 |
| 2 · 技能执行与采样 | B | 训练视觉策略，编写配方执行器和预算计数器，冻结后采集学生尝试 | `skills.pt`、执行接口、BC 快照、训练曲线与独立尝试表。每次尝试能还原终止原因 |
| 3 · 高层模型 | C | 训练规划器与三头评估网络，完成分组验证、校准及对照分析 | `planner.pt`、`evaluator.pt`、预处理参数与评分接口。报告各技能样本数、误差和适用范围 |
| 4 · 集成与评测 | D | 实现约束选择、紧急中断和提交接口，完成配对实验、回放及材料整合 | 可导入的 `submission.agent`、逐地图结果、消融和最终压缩包 |

**协作方式。** A 先交数据格式和小批示范，三基线可后台运行。B 先交统一执行接口，再交冻结权重及结果数据。C 可直接用 A 的整局标签训练规划器，收到 B 的记录后训练评估网络。D 提前用固定分数开发选择器和回放功能。四人各按约 25% 工作量安排。A 承担环境排障和基线运行，B 负责耗时的在线采样，C 负责两个小模型的离线训练及预测误差分析，D 负责整局评测与集成。每人随阶段交付对应图表、报告内容和展示页，D 统一汇编。

## 3. 技能定义与训练数据

### 3.1 候选技能及终止条件

首版只对下列四个技能排序。采木和庇护使用共享视觉模型，工作台和木镐采用配方执行器。脱险、已封顶后的等待和有食物时的进食由独立规则处理，避免大量等待样本主导规划器训练。

| 技能 | 启动条件 | 单次尝试成功证据 | 初始时限 H |
|---|---|---|---:|
| `wood` 采木 | 还需要木材，尚有搜索时间 | 相对开始时新增至少 1 个原木。需要更多时可以再次选择 | 1200 刻 |
| `table` 工作台 | 有工作台可放置，或现有材料可合成；尚未放好 | 执行 `place_table` 后工作台计数减少，记录放置位置 | 400 刻 |
| `pickaxe` 木镐 | 已放置且可接近工作台，原料可满足缺少的木板、木棍和木镐配方 | 背包新增木镐 | 400 刻 |
| `shelter` 庇护 | 尚未确认有效庇护，无需事先做出木镐 | 满足下述竖井与封顶判据 | 2400 刻 |

时限为初始实验参数。`wood` 的单次增量用于高层反复决策；报告中另按课程口径统计累计 3 原木，二者分开。每次技能选择后持续执行直至成功、失败、超时或安全中断，不在每个底层动作后切换目标。

**庇护证据。** 按 [TaskTracker][tasks] 记录第一次向下挖掘前的锚点。要求水平偏移不超过 1.5 格、当前位置比井口低至少 1 格、井内记录到的最大深度至少 2 格、实际消耗封顶方块且看不见天空。换地点不能重写课程锚点。记录“已遮蔽”“有效封顶”“及时封顶”三项，避免将树荫或天然洞穴记为已建成庇护所。

### 3.2 三类数据及其监督信号

| 数据集 | 来源与粒度 | 输入 | 标签与用途 |
|---|---|---|---|
| `actions.npz` | 专家示范和底层 DAgger，每次宏动作一条 | 画面、标准状态、当前目标、合法动作掩码 | 专家动作编号，监督底层控制器 |
| `choices.jsonl` | 整局专家示范及可选的学生状态重标注，每个规划决策点一条 | 决策前状态、可行技能集合、近期进展 | 专家此刻希望执行的技能，监督规划器 |
| `attempts.jsonl` | 冻结学生执行器的独立尝试，每次技能调用一条 | 启动前状态、实际选择的技能、时限 | 真实成败、经过的游戏刻和危险事件，监督评估网络 |

**现有数据缺口。** [imitation.collect][il] 仅保存 `vec / pov / mask / labels / groups`。其中 `labels` 是宏动作编号，`groups` 是地图种子。单技能任务编号只说明本局安排了哪项任务，不能作为整局中“该选什么”的专家标签。异步并行采样还会交错不同环境的记录，不能用相邻行推断同一技能耗时。

**新增字段。** 通过 `run_id, worker_id, episode_id, decision_id` 关联记录。保存 `seed, split, controller_version, source` 作为审计字段。每次尝试记录 `start_tick, end_tick, goal, H, end_reason, inventory_delta, max_health_drop, min_air, died`。画面和向量用样本索引引用。只有决策前可获得的特征进入模型。种子、未来状态、执行结果、特权观测和专家标签不作为推理输入。

**数据隔离。** 训练与离线验证可用种子 1000–1999，统一按 `seed % 20 == 1` 留出验证地图。开发地图建议 2000–2009，专用于整局配置选择。三类数据共用一份地图划分，同一地图的轨迹和重标注不得跨集合。官方种子 `11, 23, 47, 83, 149, 211, 307, 401, 503, 607` 只用于最终对照和报告。

### 3.3 采集顺序与预算

1. **动作示范。** 沿用 [专家技能][expert] 的 `wood`、`shelter` 分支，先采两个环境各 3000 个决策。统计动作分布、各技能成功局数和验证集覆盖。实际命令见第 7 节。
2. **整局示范。** 新增高层专家函数 `choose_goal(state, memory, feasible)`，由 `Expert.survival_strategy` 在出生、技能完成、失败、超时及脱险后调用。先记录目标，再调用对应专家技能。按材料优先、提前庇护等不同时间和资源条件覆盖多条路径，避免只出现固定顺序。首批建议采集 20 局纯专家演示，查看每个目标在多选状态下的分布后再决定补采。
3. **底层训练。** 使用类别加权交叉熵做 BC，再进行两轮 DAgger。学生走到的状态由专家标注，专家接管概率初始为 0.5、0.25。只要专家参与执行，结果就不能充当纯学生能力标签。保留每轮快照，在开发地图比较采木和封顶效果。
4. **独立尝试。** 冻结选定的学生视觉模型、配方规则和重试逻辑。用不依赖评估器的探索调度采样，先排除不可行与高危动作，再以专家偏好为主、少量随机选取其他可行技能。初始探索率可取 20%。记录实际选择概率，检查技能和状态覆盖。**仅为实际执行的技能写结果标签**，未选技能保持未知。可并行查询专家的首选目标供规划器纠错，专家不得接管本次执行。
5. **结算。** 从 [TaskEnv.step][taskenv] 记录技能经过的游戏刻，并在底层交互处累计危险事件。[并行环境][vec] 会在结束时自动重置，须使用 `final_obs` 和当局终止信息，禁止把下一局的出生状态接到旧轨迹。系统崩溃和采集进程截断单独标记并排除出标签集，保留其实际消耗记录。

| 交互用途 | 决策步预算 | 局数预算 |
|---|---:|---:|
| 底层 DAgger 与学生参与的纠错 | 10000 | 20 |
| 冻结学生的技能尝试与高层重标注 | 60000 | 60 |
| 开发地图选型及覆盖不足时的补采 | 30000 | 20 |
| **全组共用上限** | **100000** | **100** |

以上是分配上限，不是保证能够获得的样本量。阶段内任一额度用尽即停，未用额度可在总账内调配。参考 [train_ppo][ppo] 在派发前为并行动作和未结束局预留额度，跨进程、跨轮和续跑延用总账。一次宏动作选择计一次交互决策，单独记录高层选择次数和实际游戏刻，不能用 `--total-ticks` 或每环境 `--steps` 替代全局限额。纯示范、基线、消融评测及离线训练轮数单独披露。

## 4. 高层规划器训练

### 4.1 决策点和目标标签

高层规划器学习专家偏好 `π(g | s, M)`。其中 `s` 是决策前的标准状态，`M` 是四维可行技能掩码。与高层标签对应的是**专家想选择的目标**，即使后续学生执行了其他技能或专家最终失败，这条记录也只表达当时的决策偏好。

- 整局专家在每次交接时输出 `expert_goal`。例如拥有足够木板、时间充足、尚未放工作台时可标记 `table`；同样的物资但庇护时间不足时可标记 `shelter`。先判断危险和前置条件，再给出目标。
- 专家高层决策优先使用学生可见的状态，避免模型被要求从不可见坐标推断唯一正确目标。底层专家仍可利用特权观测标注具体动作。
- 对无可行目标、只有一个合法目标、强制脱险和已封顶等待等场景，保留日志，跳过偏好损失。样本统计须列出真实多选决策数。若只有一条固定路径，应补采不同资源和天色条件，不能靠重复同一目标的每一帧扩大样本数。

### 4.2 特征、模型与优化

| 项目 | 首版设置 |
|---|---|
| 状态特征 | 生命、饥饿、氧气、光照、剩余时间、背包、手持物、工作台相对位置、累计资源、首次开挖位置、受伤和受阻历史、上次技能及其结果 |
| 消除信息泄漏 | 从 [features.vectorize][features] 移除任务 one-hot，或始终固定为 `survive_day`。禁止把本次 `expert_goal` 编入状态。只在底层执行时传入当前技能编号 |
| 网络 | 标准化数值特征与候选掩码拼接，MLP 两层 64、32 单元，ReLU，输出四个 logits。首版不另训视觉主干 |
| 损失 | 对非法技能屏蔽 logits，在可行集合上做 softmax。最小化 `−log π(g_expert | s,M)`，按目标频次做温和重采样时须重新检查偏好分布 |
| 训练 | Adam，初始学习率 0.001，批量 32，最多 40 轮。验证集交叉熵连续 5 轮不改善则早停。先训练专家记录，再合并独立学生轨迹上的重标注记录重训 |
| 验证与导出 | 在多选决策上报告每类样本数、宏平均 F1、交叉熵与混淆矩阵，重点分析采木与转入庇护的混淆。保存归一化参数、技能顺序及 `planner.pt` |

高层重标注与 [分层模仿学习][hil] 的思路一致。首版只在已访问的学生状态补标签。若需要严格的高层 DAgger 迭代，须再次运行更新后的高层策略、查询专家并聚合数据，同时扣减剩余训练额度。规划器的分类准确率仅表示对专家的模仿程度，规划质量由整局结果评定。

## 5. 技能评估网络训练

### 5.1 预测对象与标签

以一次冻结执行器的技能尝试为一个样本。输入为启动时状态 `s`、实际选择的候选技能 `g` 及允许的执行时间 `H`。在正式推理中，将同一状态分别与各可行技能配对，批量计算输出。使用同版本、同终止规则的数据。更换底层权重、配方程序或重试策略后，重新采集或验证预测是否仍然可靠。

| 输出 | 标签与模型 | 验证指标 |
|---|---|---|
| 成功概率 `p` | 满足第 3.1 节条件、用时不超过 H 且仍存活记 1。真实超时、死亡、执行失败或按约定安全中断且未完成记 0。Sigmoid + 二元交叉熵 | 分技能 Brier 分数、分组预测均值与实际成功率 |
| 成功耗时 `T80` | 仅用成功样本。按实际游戏刻 `Δt = end_tick − start_tick` 除以 H，划分 `(0,0.25]、(0.25,0.5]、(0.5,0.75]、(0.75,1]` 四档。Softmax + 四分类交叉熵 | 成功样本的时间中位数绝对误差、T80 覆盖率与各档样本量 |
| 风险概率 `r` | 本次尝试期间出现死亡、相对开始生命值最大下降至少 4 点、氧气低于 30，或触发预先定义的紧急脱险，任一发生记 1。其他完整尝试记 0。Sigmoid + 二元交叉熵 | 正负样本数、风险召回率、误报率和 Brier 分数 |

风险阈值是项目设计参数。风险指标衡量该技能在当前执行规则下触发危险的概率。采集时保存最小氧气和最低生命值，避免只检查结束状态。成功与风险可同时为 1，普通超时也可能没有发生危险，因此风险不能用 `1 − p` 代替。主动重规划导致的提前截断若不属于预定义终止事件，应按未完整观测处理，不得伪造失败标签。

**时间解释。** 将四档概率由短到长累加，首次达到 0.8 的时间档上界乘以 H 得到 `T80`。它表示已成功样本中的保守用时估计，不能解释为在该时长内有 80% 的无条件成功率。若只剩 t 刻，可用 `p × F(t | 成功)` 近似按时完成概率，`F` 由时间档累加得到，分桶内按已完整覆盖的档计算。超时样本进入成功与风险损失，不把 H 当成成功耗时。

### 5.2 样本示例

下表为标签生成示例，非实测数据。三行分别来自三次独立执行。

| 技能 | 上限 H | 实际经过 | 观测结果 | 成功 | 耗时档 | 风险 |
|---|---:|---:|---|---:|---|---:|
| 采木 | 1200 | 480 | 新增原木，生命未下降 | 1 | 第 2 档 | 0 |
| 庇护 | 2400 | 2400 | 到时仍未封顶，无危险事件 | 0 | 不计损失 | 0 |
| 工作台 | 400 | 128 | 放置成功，期间生命下降 4 点且未中断 | 1 | 第 2 档 | 1 |

若同一决策点专家建议 `table`，探索调度实际选择了 `wood`，则 `choices` 写入 `table`，`attempts` 仅写本次 `wood` 的实际结果。对 `table` 不生成假想的成功或失败标签。

### 5.3 共享特征、联合损失与校准

使用独立于规划器的 MLP，共享层 64、32 单元。拼接状态、候选技能 one-hot 和归一化 H。可以追加冻结底层视觉编码器的低维特征，并单独验证其增益。三个输出头分别输出 1、4、1 个 logits。共享层根据三项损失共同更新。

```text
L = BCE(成功标签, p) + λt · CE(时间档, q | 成功) + λr · BCE(风险标签, r)
```

各项按有效样本数分别求均值，初始 `λt = λr = 1`。当前批没有成功样本时跳过时间损失。先以未加权二元交叉熵建立概率基准，使用 Adam、学习率 0.001、批量 32，按留出地图的联合损失早停。按技能与资源条件分别检查误差，比较“每项技能固定成功率、耗时分位数与风险发生率”的简单基准。

- **概率校准**　按地图留出独立校准样本，数据充分时使用温度缩放。样本不足以再划分时直接报告未校准结果，不用正式种子选阈值。预测概率只对采样覆盖的状态与当前执行器有效。
- **小样本处理**　某技能缺少成功样本时，耗时采用技能时限并标为低置信。风险正例过少时保留安全规则，报告正例数量，不能把零事故解释为零风险。新增采样只用剩余训练额度。
- **导出**　`evaluator.pt` 保存网络、归一化参数、分桶边界、风险定义、技能映射和执行器版本。技能评估与规划器可并行训练，禁止用评测回放更新任何参数。

## 6. 运行时决策与路线 3 的差异

**决策顺序。** 紧急危险优先处理。已有效封顶且状态稳定时保持等待。其余时刻在技能交接点根据资源前置条件生成候选集，先为庇护预留时间，再排除明显来不及完成的可选技能。若超出及时封顶截止点仍未庇护，保留庇护与脱险分支。采足 3 个原木和拥有木镐都不构成庇护前提。

令 `B` 为每个技能可支配的游戏刻数。采木、工作台和木镐共用 `B = max(0, 12600 − 当前刻 − T80(庇护) − 安全余量)`，预算为零时转入庇护。庇护本身按距离第 12600 刻的剩余时间估分，逾期后按距离本局上限的剩余时间估分，不能因错过及时封顶而禁用庇护。用 `min(H,B)` 作为可用时间上限查询成功时间分布。对可行目标采用以下初始排序规则，各项无量纲。

```text
按时成功概率  p_deadline = p × F(min(H,B) | 成功)
目标分数      S = α · log(π + ε) + β · p_deadline − γ · T80 / max(B,1) − δ · r
```

首轮可取 `α=0.25、β=1、γ=0.25、δ=1、ε=0.000001`。这些系数由开发集选定并冻结。课程时限、资源可行性、紧急脱险优先于排序分数。评分只是当前决策点的局部排序，未保证整局最优。

**执行控制。** 正式评测每次只发一个底层动作。复用 [MacroAgent][agents] 按训练时每拍 8 刻展开宏动作，评测默认 `action_repeat=1`。现有队列可能连续发送几十刻动作，紧急检查应在发送队列前执行。若提前中止，修正已预记的时钟、待确认放置和技能结果。普通重试依据动作意图触发，原地等待不计移动失败。

| 维度 | [路线 3 默认实现][ppo] | 本方案的增量 |
|---|---|---|
| 学习目标 | BC、DAgger 初始化后使用 PPO 与衰减的模仿损失优化宏动作策略 | 单独监督专家目标偏好和学生执行结果，首版不依赖 PPO |
| 推理结构 | 课程 `PolicyAgent` 通常以固定 `survive_day` 目标编码连续选择宏动作 | 在技能边界重选目标，依据成功率、时间分布和风险调度共享视觉策略与配方执行器 |
| 可验证贡献 | 主要比较整局策略及其训练组件 | 可分别移除规划偏好、能力评估、时间和风险项，定位改进来自哪一层 |

已有研究覆盖分层模仿、技能搜索和可行性估计。项目贡献是将三种监督数据与课程的生存期限、技能证据绑定，并验证组合后的效果。未完成等预算、同地图的路线 3 对照前，不报告相对性能优势。

## 7. 分阶段代码与权重复用

下表区分课程已有功能和本组拟新增模块。命令为在课程仓库根目录执行的起点，使用课程指定的 Linux x86_64 或 WSL2、Python 3.8、JDK 8 和 MineRL 0.4.4 环境。先完成相应 TODO。文中超参数和采集量均为初始设计，尚未运行训练。

| 阶段 | 直接复用的作业代码 | 本组负责的实现与权重 |
|---|---|---|
| A · 数据 | [agents.py][agents] 的 `DaytimeScript`、[expert.py][expert] 的技能、[TaskEnv.expert_action][taskenv]、[vec_env.py][vec]、[imitation.collect][il]、[mcrl.py][cli] 的 `demo / eval` | 补 `DaytimeScript.choose`，白天采木和合成，夜间潜行，不主动搭庇护所。补 `Expert.survival_strategy`，在 `scripts/collect_hierarchy.py` 记录目标和决策前状态。产出动作数据、目标数据与基线结果 |
| B · 执行器 | [features.py][features]、[models.py][models] 的视觉编码、[macros.py][macros] 的动作与掩码、[imitation.py][il] 的 `train_bc / run_dagger` | 补 `bc_step`。在 `mc_rl/skill_policy.py` 封装目标条件策略及配方，在 `scripts/collect_attempts.py` 记录技能结果。冻结并导出 `skills.pt` 和对应执行配置 |
| C · 两个高层模型 | [features.py][features] 的观测预处理、[tasks.py][tasks] 的事件定义、[models.py][models] 的模型保存与加载约定 | 新增 `mc_rl/planner.py`、`mc_rl/skill_eval.py` 和 `scripts/train_high.py`。按第 4、5 节独立训练，提供 `plan(state, mask)` 和 `evaluate_skills(state, goals)`。导出 `planner.pt` 与 `evaluator.pt` |
| D · 系统 | [MacroAgent][agents]、[宏动作展开][macros]、[submission_template.py][template]、[官方评测][official]、[评测记录器][evalcli]、[回放渲染][render] | 新增 `scheduler.py`、`recovery.py`、`scripts/record_skill.py` 和 `submission.py`。加载 B、C 的三份权重，整合按刻中断、跨局重置、统计和可视化 |

**A 采集底层示范。** 该命令产生 `demo_0.npz`，即第 3 节动作数据的初始部分。整局目标需另行采集，单技能示范不包含目标切换标签。

```bash
xvfb-run -a python scripts/mcrl.py demo --run runs/skills/demo \
  --tasks wood,shelter --fixed-tasks wood,shelter --num-envs 2 \
  --steps 3000 --train-seeds 1000-1999 --pov-size 64 --seed 0
```

**B 训练初始策略。** 先按统一种子划分检查 `groups`。以下命令使用仓库默认示范文件名。若包含留出地图，先拆分并将 `--demos` 指向训练子集。DAgger 同样按地图隔离并接入全组计数器。

```bash
python scripts/mcrl.py bc --run runs/skills/bc \
  --demos runs/skills/demo/demo_0.npz --arch cnn \
  --epochs 12 --lr 0.0003 --balance 0.5 --pov-size 64
```

### 外部论文、代码和已有权重

外部资源按可借鉴的具体模块列出。课程提交版仅依赖课程框架和本组实现。未下载或运行下列外部权重，权重入口不代表能直接用于课程环境。

| 阶段 | 已公开的代码与权重 | 对本方案的用途与适配边界 |
|---|---|---|
| A · 技能定义 | [Plan4MC](https://arxiv.org/abs/2303.16563) 的 [技能依赖表](https://github.com/PKU-RL/Plan4MC/blob/main/skills/skills.yaml)、[任务分解](https://github.com/PKU-RL/Plan4MC/blob/main/skills/task_decompose.py)、[技能权重目录](https://github.com/PKU-RL/Plan4MC/tree/main/skills/models) 含 `log.pth`、`place.pth` | 参考技能前置条件和物资依赖，生成可行集合。模型基于修改过的 MineDojo，动作与观测需另行适配 |
| B · 数据聚合 | [DAgger](https://proceedings.mlr.press/v15/ross11a.html) 的 [第三方实现](https://github.com/HumanCompatibleAI/imitation/blob/master/src/imitation/algorithms/dagger.py) | 参考专家接管概率和跨轮聚合，实际采集使用课程 `run_dagger`，按同一技能向专家查询动作 |
| B · 视觉控制 | [MineStudio 代码](https://github.com/CraftJarvis/MineStudio)及其发布的 [VPT Early Game](https://huggingface.co/CraftJarvis/MineStudio_VPT.bc_early_game_2x/tree/main)、[STEVE-1](https://huggingface.co/CraftJarvis/MineStudio_STEVE-1.official/tree/main) 权重。[OpenHA](https://proceedings.mlr.press/v306/wang26do.html) 的 [推理代码](https://github.com/CraftJarvis/OpenHA/blob/main/examples/rollout_openha.py) 与 [7B 权重](https://huggingface.co/CraftJarvis/minecraft-openha-qwen2vl-7b-2509/tree/main) | 参考早期资源获取、目标条件控制和动作解码。上述模型均有独立输入与动作表示，不能把参数直接载入课程 CNN |
| C · 高层规划器 | [Hierarchical Imitation and Reinforcement Learning](https://proceedings.mlr.press/v80/le18a.html) 的 [作者代码][hil] | 参考高层子目标标注、分层行为克隆和学生状态重标注。原代码使用其他任务和旧版深度学习框架。本组四技能分类器使用 `choices` 从头训练 |
| C · 耗时估计 | [MC-Controller](https://arxiv.org/abs/2301.10034) 的 [pred_horizon](https://github.com/CraftJarvis/MC-Controller/blob/master/src/models/simple.py)、[horizon_loss](https://github.com/CraftJarvis/MC-Controller/blob/master/src/utils/loss.py) 和 [作者提供的模型入口](https://github.com/CraftJarvis/MC-Controller#model-checkpoints) | 参考离散时间预测。原模型面向 MineDojo 和 MineCLIP。本组改为预测成功条件下的四档用时，按本组执行器数据拟合 |
| C · 风险估计 | [Recovery RL 的 QRiskWrapper](https://github.com/abalakrishna123/recovery-rl/blob/master/recovery_rl/qrisk.py) | 参考独立风险估计与恢复机制。原实现学习风险价值函数。本组用单次尝试中记录的危险事件做二分类 |
| D · 调度与恢复 | [SayCan](https://say-can.github.io/) 的 [桌面任务示例](https://github.com/google-research/google-research/tree/master/saycan) 和 [HiSTEVE 1.0](https://arxiv.org/abs/2610.31162) 的 [Harness](https://github.com/Andytonglove/HiSTEVE-1.0/blob/main/src/histeve/harness.py)、[Executor](https://github.com/Andytonglove/HiSTEVE-1.0/blob/main/src/histeve/executor.py) | 参考任务偏好与可行性联合决策、交回控制权和失败重试。用课程背包、位置与遮蔽证据替代外部判定器 |

**权重选择。** 现有资源中未核实到能直接预测这四项技能偏好的规划器权重，也未核实到与本组执行器、时限和风险定义匹配的评估网络。两个高层网络的关键依赖是 A 的专家选择和 B 的真实执行结果。

## 8. 评测、消融与提交

### 8.1 对照设计

冻结模型、阈值和策略版本后，按相同的 10 个官方种子逐图配对。主指标为中位存活步数和完成一天局数。完整方案还要与所有学习组件同时关闭的纯规则版本直接比较，报告中位数差值和各地图的胜、平、负。同步报告收集 3 原木、放置工作台、获得木镐、有效封顶、及时封顶及同局完成工具与庇护的局数。小样本同时给出分子、分母和逐局记录。

| 对照 | 固定条件与改动 | 要回答的问题 |
|---|---|---|
| 课程基线 | `noop`、`daytime`、`random_macro` 与完整方案，记录各自分辨率和动作重复 | 自研策略在生存和技能上是否有改进 |
| 两个高层模块的组合 | 固定底层、可行集合与安全规则。均关闭时用固定优先级和时刻切换，仅规划器时按 π 排序，仅评估器时设 α 为 0，完整方案使用第 6 节公式 | 专家偏好与学生能力估计各自贡献多少 |
| 时间、风险消融 | 去掉时间项时同时用 p 替代按时成功率、令 γ 为 0 并改用固定庇护预留。去掉风险项时令 δ 为 0。均保留紧急中断 | 耗时估计能否降低封顶超时，风险预测能否减少受伤 |
| 底层学习消融 | 固定同一规则调度，对比固定扫描和定时挖掘、纯 BC、BC 加 DAgger | 学习和纠错是否改善采木与庇护，避免将不同执行器混用同一评估网络 |

### 8.2 正式接口与材料

- **推理入口**　参照 [提交模板][template] 导出模块级 `agent(observation, env) → action`。声明 `pov_size=64`，从相对目录加载三份权重，支持 CPU。检测 `env` 对象身份变化后清空动作队列、技能状态及计时。导入时不启动训练、游戏或联网。
- **正式评测**　使用原版 [evaluate(agent) 与 write_report][official] 导出生存结果。课程 CLI 没有本自定义策略的专用入口。额外记录同局可验证事件，回放由独立脚本调用 [save_replay / render_replay][render] 生成。现有 [CLI 记录器][evalcli] 的 `newly` 和 `score` 有占位值，按真实状态变化核算技能，独立回放不得与另一次运行拼成同局成果。
- **报告证据**　展示主对照、各技能样本量与校准误差、训练决策步和局数总账、技能得分表截图和按死因分类的失败分析。标明每个里程碑由视觉策略、配方规则还是紧急控制完成。只靠封顶等待会限制技能得分，首版不承诺覆盖火把等所有进阶技能。区分课程硬性要求、项目设计参数与实测结果。报告和展示注明论文、外部实现及实际采用范围。
- **打包**　按 [仓库第 5.1 节][spec] 以组长学号作为顶层目录及 ZIP 文件名，内部使用英文文件名。`code/` 收录本组新增和修改的源码，`weights/` 仅保留正式加载的权重，材料与提交入口同级。

```text
组长学号/
├── submission.py
├── code/
├── weights/
│   ├── skills.pt
│   ├── planner.pt
│   └── evaluator.pt
├── results/
│   ├── policy.json
│   ├── noop.json
│   ├── daytime.json
│   ├── random_macro.json
│   ├── dashboard.html
│   └── replay/episode.html
├── report.pdf
└── pre.pptx
```

[hil]: https://github.com/hoangminhle/hierarchical_IL_RL
[spec]: https://github.com/SeasonMist/Homework2-MC/blob/main/Homework2-Minecraft.md
[changes]: https://github.com/SeasonMist/Homework2-MC/blob/main/CHANGELOG.md
[ppo]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/ppo.py
[cli]: https://github.com/SeasonMist/Homework2-MC/blob/main/scripts/mcrl.py
[agents]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/agents.py
[evalcli]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/evaluate.py
[expert]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/expert.py
[taskenv]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/task_env.py
[vec]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/vec_env.py
[il]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/imitation.py
[features]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/features.py
[models]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/models.py
[macros]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/macros.py
[tasks]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/tasks.py
[render]: https://github.com/SeasonMist/Homework2-MC/blob/main/mc_rl/render.py
[template]: https://github.com/SeasonMist/Homework2-MC/blob/main/submission_template.py
[official]: https://github.com/SeasonMist/Homework2-MC/blob/main/survive_day/eval.py
[env]: https://github.com/SeasonMist/Homework2-MC/blob/main/survive_day/survive_specs.py
[constants]: https://github.com/SeasonMist/Homework2-MC/blob/main/survive_day/constants.py
[scoring]: https://github.com/SeasonMist/Homework2-MC/blob/main/survive_day/scoring.py
