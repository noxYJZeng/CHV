# CHV 代码复核：重设计依据

复核版本：`c8d5d6469c727d06db3976bee52bfaed900e4622`，分支 stage2。
输入：用户上传的 CHV_CODEX_HANDOFF.md、仓库研究记录、实际实现及已有测试。
本次工作为代码阅读、研究设计与文档交付，没有修改训练代码或提交远程作业。

完整方案：[CHV vNext 重设计](CHV_REDESIGN_V2.md)。

## 1. 三条实现路径实际做了什么

| 路径 | Writer 输入 | 奖励/监督 | 执行者 | 对应结论 |
|---|---|---|---|---|
| 旧 Stage 1 | 源题完整 episode，要求抽象可复用 skill | 固定 scorer 下 sigmoid(5Δ) 与目标题分支回报的协方差 | scorer 为 π0 | 学的是打分代理；实际执行增益需要另测 |
| X1 | 当前题 L1 + 遮蔽 A 表 | 冻结执行者新的实际执行平均 F1 | W0 的 Group-1 GRPO s17 | 学的是特权反馈条件下的局部建议 |
| 旧 Actor Stage 2 | 完整 episode → skill → 对同一 episode 的动作重评分 | Actor GRPO + SEED gated OPD + KL | Actor 持续更新 | 这条 hindsight/OPD 通路与 X1 的在线建议通路不同 |

依据：`chv/writer_trainer.py:163` 的 downstream、`:182` 的 targets_for；`chv/scripts/x1.py:356` 的 _grpo；`chv/stage2/trainer.py:109` 的 _skills 与 collect。

X1 的“CHV”与“只用最终 F1 的 writer RL”在奖励形式上是同一个算法；反事实来自其输入 A 表。因此新的归因对照应改变反馈输入并保持奖励和预算一致，不能把这两个名字当成已有的两个不同奖励算法。

## 2. 已确认的实现性质

### 2.1 Δ 不是动作概率质量的净变化

`chv/scorer.py:57` 取 query/answer 内容 token 的平均 logprob。它没有对完整候选动作重新归一化，也省去了动作标签及其前缀概率。
协方差是明确可算的统计量，但它不等于建议后实际策略的期望回报改善。动作类型变化尤其可能发生在未被主评分覆盖的位置。

设计决定：保留 HA/Δ 为历史与机制诊断；writer 的主训练和检验使用实际执行结果。

### 2.2 OPD 梯度是正权重模仿采样 token

`verl/trainer/ppo/core_algos.py:495` 中 teacher 与 gate 均 detach，单 token 项为 g(l_teacher−l_actor)，对 l_actor 的导数为 −g，且 0<g<1。
它通过权重大小区分 token，对已有坏动作没有显式负优势。这是损失的设计性质，不是代码实现错误，也不能单独解释历史负结果。

设计决定：新 Actor 主通路先直接学习经执行验证的下一动作，完整保留 search/answer 标签；SEED OPD 保留为独立参考臂。

### 2.3 状态采样分布会受筛选改变

`chv/fork.py:23` 的旧候选只取非最终搜索决策；`sample_fork_episodes` 最多重试四次。
`chv/scripts/x1.py:97` 同样最多四次寻找“第一步搜索且有第二步”的 L1 状态。
这些样本对应条件分布，不能直接等同自然答题分布。

设计决定：训练可用明确的 L1 条件状态；最终 Actor 从所有问题起点自然运行，早答和未到 L1 的题保留在最终分母。

### 2.4 A 表聚合已有正确的语义处理

`chv/x1.py:49` 合并相同 query，所有 answer 合成一行，隐藏泄漏 query，排除 invalid 并记录数量。
回答候选已终止，重复 R 次不会产生 R 个独立答案。混合 search/answer 的高 A/B 相关不能充当搜索分支可靠性的证据。

设计决定：保留聚合逻辑；增加每行独立动作数、独立延续数与方差，搜索分支单独做可靠性报告。

### 2.5 逐请求种子接口可复用，旧 batch seed 不能宣称完全配对

`VLLMPolicy.generate` 默认请求种子为 seed×1000003+batch_index。
`run_episodes` 默认只传每步全局 seed；active batch 变化会改变后续请求的 index。
X1 训练的 `_execute_advice` 已使用显式 seeds，可保持 base_seed+step；X1 开发评估为兼容 W0 仍复用旧 continue_with 路径。

设计决定：新实验每个逻辑请求保存独立种子清单，改变 batch 切分不改变请求身份；最终仍须保存真实输出，种子配对不保证硬件级逐 token 重现。

## 3. 新运行之前应处理的工程项

| 观察 | 影响 | 新实现要求 |
|---|---|---|
| X1 多处仅凭输出文件存在跳过阶段 | 目录复用时可把旧配置的产物当成新产物 | 输入哈希、代码 SHA、配置与阶段完整性共同决定可复用性 |
| checkpoint.py 保存 adapter、optimizer、next_update，不保存 RNG | 故障恢复不保证与连续训练完全一致 | 保存 Python/NumPy/Torch CPU/CUDA RNG、数据游标与请求 ledger |
| X1 resume 未裁掉 groups/log 中 checkpoint 后的条目 | 重算更新可能在日志中重复 | 按 committed update 截断或幂等覆盖；保留失败尝试审计记录 |
| 相同 sync/uN 路径可能在恢复后对应新权重 | path→LoRA ID 缓存无法单靠路径识别内容变化 | adapter 内容哈希进入版本/ID；重启加载后验证身份 |
| _phase 在 yield 后才记成本，默认 gpus=1 | 失败阶段可能漏记；双卡作业总分配成本未反映 | finally 记录阶段；sacct 的实际 AllocTRES×Elapsed 为作业成本依据 |
| 训练日志保存 exec_f1/type，却不完整保存续写动作与 request metadata | 难以复核训练奖励来源 | 原始动作、query、文档 ID、种子、提示 hash、截断信息和评分全部落盘 |
| KL 只在非零优势 items 上算，零优势组不更新 | “KL 系数恒定”不等于所有样本均受 KL 约束 | 新协议明确 KL 在所有完整采样输出上计算，分别记录策略项与 KL 项 |
| evaluator 取至多 1000 题；比较函数按交集配对 | 缺失题可被静默漏出比较 | 全集 manifest、严格集合相等检查、缺失即分析失败 |
| eval_policy 当前只汇总 per-question F1/EM | 答案错误无法回溯 | 最终评测保存逐步动作及完整轨迹，汇总由原始文件生成 |

这是对当前代码路径的复核；没有据此声称历史 ICE 运行已经受到上述所有风险影响。

## 4. 训练池总数的更正

代码默认 v1 非训练池：64+128+128+300+300=920。
代码默认 v2 新池：600+1200+2000+1000=4800。

因此，使用旧报告的原始题数与额外排除数：

169615 − 920 − 4800 − 4628 = 159267。

上一版草案只减 4628，遗漏已有池划分，关于“总数对不上”的判断撤回。实际 ICE manifest 仍需记录这几类及其 ID；代码的默认数值解释得通，不代替文件级审计。

“训练池覆盖 159267 题”也不等于模型遍历过全部题。Stage2Config 为 100 updates×64 questions，每次从池随机抽样，一个 run 最多 6400 次问题抽取，唯一问题数还会更少。

## 5. 本次验证

在当前 CPU venv 执行现有 tests_chv：97 passed，35 skipped，1 warning，9.81 秒。
跳过项依赖当前未缓存且网络不可达的 Hugging Face tiny model；没有运行 GPU/vLLM/Slurm 训练。
已有测试覆盖 A 表聚合、可见答案例外、建议格式、种子安排、重复执行接口、X1 决策等。通过这些测试不代表研究假设成立。

## 6. 与交接文档的关系

沿用：writer/执行者分离、实际执行 F1、A 与奖励样本隔离、64-token 建议、只干预下一动作、全部状态保留、历史结论原样保存。
扩展：明确训练期特权反馈到最终无反馈 Actor 的路径，增加无分数反馈与直接分支蒸馏对照，全量评测、资源对账和可验证恢复。
本次用户要求重新设计；交接文档第 9 节“立即提交 X1”的旧指令不作为本次动作授权。
