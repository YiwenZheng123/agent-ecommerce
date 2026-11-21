# Ch07 电商智能客服：会话上下文选择与分层管理 — 设计 Spec

- 日期：2026-11-19
- 前置：Ch06 分流器正式版（`docs/superpowers/specs/2026-11-18-ch06-intent-router-design.md`）已合入 main
- 理论依据：用户提供的《理论学习：上下文选择与分层管理》总结（2026-11-19 对话中粘贴）
- DDL：用户在需求里给出两段（conversations 加 `summary` / `summary_upto_msg_id` / `layer1_from_msg_id`，新建 `conversation_summaries`），§8 原样采用
- 开发记录：`dev-notes/ch07.md`（每个阶段完成即追记，不许收尾时一次性补）

## 1. 意图与目标

**为什么做**：ch01 起一直用「留最近 N 轮 + 按 token 预算从最老的一问一答成对裁掉」的滑窗（`app/memory/trimming.py`，预算写死 `HISTORY_TOKEN_BUDGET=2000`）。它只看位置不看内容：用户十几轮前报过的订单号、问过的商品一旦被挤出窗口，指代消解和主力 Agent 就都看不到了。本章把它升级成分层上下文：越近越完整，越远压得越狠；预算从模型窗口倒推；压缩走后台，不让用户等。只管单通会话。

**设计原则**（来自理论总结）：便宜的手段扛得住，就先别上贵的；装得下就不压，压缩是成本不是美德；State 里的原始历史只进不出，分层只作用于每轮调模型前现拼的那份精简版；边界靠 id 表达、降级只挪 id 不搬数据，前缀逐字节稳定，缓存才保得住。

### 目标

1. **三层结构**：层 1（最近）原文一字不压；层 2（中间）按规则截短，不调模型；层 3（最远）后台异步压成一段段梗概，只追加。边界由 `conversations.summary_upto_msg_id`、`conversations.layer1_from_msg_id` 两个 id 划出，梗概存独立的 `conversation_summaries` 表。
2. **后台异步摘要**：层 2 超预算就 `asyncio.create_task` 起一次摘要，压完追加新的一段、`summary_upto_msg_id` 推到触发时的层 1 起点，不阻塞当前这轮回复。旧梗概只作背景、不参与合并。触发看 token 用量、不数条数。
3. **固定拼装顺序**：`system（人设 / 红线；工具定义随 bind_tools 每轮相同）` → 层 2 → 层 1 → 用户当前这句 → **一条** user 消息「本轮材料」（梗概 + 标准问法 + 退款订单信息 + 检索证据）。梗概和证据都不进 system。
4. **预算从窗口倒推**：`历史预算 = min(N×(X+Y), 窗口 − 固定开销 − 单轮 ReAct 峰值)`，层 1 七成、层 2 三成；启动自检，连一轮都装不下就报警。中文 token 估算口径与预算一起校准，全程一个入口。
5. **State 落 LangGraph 正路**：`messages` 字段挂 `add_messages` reducer，各节点只吐新消息；完整历史靠 checkpoint 落盘，精简版每轮现拼，两者互不影响。
6. **可观测**：每轮调模型前把实际发出的上下文原样打进 `log/app.log`——主力 Agent 打 `model_ctx`，消解 / 意图共用的历史打 `history_ctx`（每轮必打）；后台摘要任务的触发 / 开始 / 完成 / 跳过 / 失败全留痕，带覆盖边界和耗时。
7. **前端多会话**：聊天页加会话侧栏（新在前、首问预览、已摘要标记），点击切换并从后端回载历史原文继续聊；「新对话」开新会话，旧会话留在侧栏；后端两个只读接口；侧栏加载失败静默降级。

### 验收（用户原文）

1. 连续聊二十轮以上，token 不爆、系统不崩。
2. 按演示配置 `MODEL_CONTEXT_WINDOW=18000 MAX_OUTPUT_TOKENS=2000 MAX_USER_INPUT_TOKENS=2000 MAX_AGENT_STEPS=3 TOOL_RESULT_MAX_TOKENS=1200 RERANK_TOP_K=5` 再聊一遍：算出滑窗 5100、层 1 预算 3570、层 2 预算 1530（2026-11-20 用户把 `SYSTEM_PROMPT_TOKENS_EST` / `EVIDENCE_TOKENS_PER_ITEM` 改为 2500 / 250；原为 5650 / 3954 / 1695）。日志里能看到完整级联：层 1 超预算就降级一批（`层1 降级 X→Y`），层 2 攒到超预算才起摘要（`summary trigger 层2 约 N token > 预算 M`），压完落成新的一段（`summary done 第N段`）；这时再问「最开始那个订单后来怎么说」，要能靠梗概里存下的订单号和诉求答对。
3. 默认窗口下聊二十轮，不该触发任何降级和摘要。
4. 日志里能看到早期轮次被后台摘要任务压缩的痕迹，且摘要生成没有阻塞该轮用户回复；grep `model_ctx` / `history_ctx` 能直接看到每轮发给模型的摘要和滑窗内容。
5. 前端侧栏能开多个会话对照、切回旧会话时历史完整回载、能接着聊。

### 非目标

- 语义检索捞历史、主题重要度留关键事实（理论篇三种选法里的另外两种，按需再上）。
- 跨会话长期记忆、用户画像。
- 摘要回炉重压 / 滚动重写。
- ch01 `ChatService`（`/api/chat` 旧路径）的上下文升级：它不在主图上，保留原滑窗，只把预算来源换成新的预算入口（§5.5）。

### 反目标（技术上能跑也算失败）

- 梗概或检索证据进了 system（单独一条 system 也不行）——上游模板会把所有 system 合并成头部块，工具定义被挤到可变内容之后，前缀缓存整段作废。
- 摘要阻塞用户当前这轮回复（同步等摘要）。
- 摘要编造对话里没出现的订单号 / 手机号 / 商品；或比原文还长。
- 已压完的梗概被再次送进模型重压（同一个事实被有损压缩多次）。
- State 里的完整历史被裁剪 / 改写（分层只能作用于发给模型的副本）。
- 默认配置下二十轮内出现降级或摘要。
- 换模型要改代码（只应改 `MODEL_CONTEXT_WINDOW` 这一个配置）。
- 中文按「4 字符 = 1 token」估算，或估算口径在不同模块各写一份。
- 同一批消息两轮渲染结果不一致（层 2 规则带随机 / 时间相关内容）。

## 2. 约束

- 技术选型定死：LangGraph State（`add_messages` + 现有 `AsyncSqliteSaver` checkpoint）+ LangChain `trim_messages` + MySQL（`conversations` / `messages` / 新表 `conversation_summaries`）。实现中发现矛盾或走不通，停下来问用户，不得自行换方案。
- 涉及库用法动手前先查 Context7。已核对（2026-11-19，已装 langgraph 1.2.22 / langchain-core 1.8.0）：
  - `add_messages(left, right)`：按消息 id 合并，id 相同覆盖、不同追加；right 里没有 id 的消息会被分配 uuid。
  - `trim_messages(messages, strategy="last", max_tokens=, token_counter=, start_on="human", end_on=..., allow_partial=False)`：只整条丢弃，不改内容（所以层 2 要自己写）。
  - `count_tokens_approximately(messages, *, chars_per_token=4.0, extra_tokens_per_message=3.0, ...)`：可传 `chars_per_token`，这就是中文校准的入口。
- 复用：ch05/06 主图、Agent 子图、runner 每会话锁、`log_turn`、`MessageRepository.append_turn`；ch04 检索与 `number_evidence`。
- 不破坏：ch06 验收行为（分流、退款子流程、订单卡片续跑）、ch05 五条验收行为仍成立；ch03 挖掘照读 MySQL `messages`。
- 流程：全程 Superpowers；不是可单测代码的任务（摘要 Prompt、token 口径校准）把 TDD 换成拿标注样例 / 评估集跑一遍。

## 3. 方案（Approaches）

### 3.1 预算里「系统提示 + 工具定义」的 token 数

| 方案 | 取舍 |
|---|---|
| **A. 配置估计值 `SYSTEM_PROMPT_TOKENS_EST`（用户选定）** | 演示配置能稳定算出 5100 / 3570 / 1530（2026-11-20 用户改估计值前为 5650 / 3954 / 1695）；改 prompt 要同步改估计值，启动自检把实测值与估计值的偏差打 WARNING |
| B. 启动时实测 | 更真实，但数随 prompt 原文漂移，验收里的三个数对不上 |

### 3.2 后台摘要任务放哪跑

| 方案 | 取舍 |
|---|---|
| **A. 进程内 `asyncio.create_task`，每会话单飞（用户选定：「只有异步任务才能不让用户等待」）** | 无新组件；不阻塞可由日志时间序证明；进程重启丢在跑的那次，但边界没推进，下一轮重新触发，不丢数据 |
| B. FastAPI `BackgroundTasks` | 挂在请求上，SSE 流结束才开始；判断逻辑落在 API 层，拿不到图内用量，要写两份 |
| C. 独立 worker + 队列 | 最稳，但单进程部署要多一套组件，A 已满足需求 |

### 3.3 工具结果不落消息表（用户选定 1A）

ch02 起 `append_turn` 把一轮的全部消息（含带 tool_calls 的 assistant 中间步、`role=tool` 的工具结果）都写进 `messages`。本章改为：**`messages` 表只写用户消息和助手最终答复（无 tool_calls 的 assistant）**，表就是聊天记录；工具调用中间步和工具结果只留在 State（checkpoint）里。摘要任务、历史接口、ch03 挖掘读的都是这份记录（挖掘本就只读 user / assistant）。代价：MySQL 里查不到当时调了哪个工具，排查看 checkpoint 或 `model_ctx` 日志。`messages.role` 枚举和 `tool_calls` / `tool_call_id` 列保留不动（老数据还在）。

### 3.4 State 消息与 MySQL 消息 id 对齐（我的决定）

两个锚点是 MySQL `messages.id`，分层却作用在 checkpoint 里的 State 消息上。做法：`append_turn` 返回插入后的行 id（只有用户消息和最终答复有），`log_turn` 把 id 写进这些消息的 `id`（`str(db_id)`）再交给 `add_messages`；中间步和工具结果不落库，由 `add_messages` 分配 uuid。归层只看每轮用户消息的 DB id（§4.1），锚点只取最终答复的 DB id，所以不落库的消息不需要 DB id。

### 3.5 ch06 旧会话不兼容（用户选定 2A）

ch06 checkpoint 里的消息 id 是 uuid、且与 MySQL 可能不一致（被放弃的暂停轮等）。上 ch07 时清空 `data/checkpoints.sqlite`（新增 `make ctx-reset`，演示前跑一次；README / dev-notes 写明），不写迁移逻辑。MySQL 旧消息保留，旧会话在侧栏仍可查看原文，继续聊时上下文从零开始。

## 4. 三层结构

### 4.1 轮与边界

- **轮**：一条用户消息 + 其后直到下一条用户消息前的所有消息（助手中间步、工具结果、最终答复）。层边界永远按**整轮**移动，不会把一轮切成两半（工具调用和工具结果不会被拆开）。
- 每轮的「键」= 该轮用户消息的 id。
- 归层规则（与 DDL 注释一致）：
  - 键 ≤ `summary_upto_msg_id` → 已进摘要，不渲染原文；
  - `summary_upto_msg_id` < 键 ≤ `layer1_from_msg_id` → 层 2；
  - 键 > `layer1_from_msg_id` → 层 1。
- 两个锚点都只存「某一轮最后一条落库消息的 id」（降级 / 摘要时取被移动那批里最后一轮的最后一条落库消息 id，通常是最终答复；建单按钮的回复也算这一轮的落库消息）。`NULL` 视为 0。
- 不变式：`summary_upto_msg_id ≤ layer1_from_msg_id`（代码断言 + 单测）。

### 4.2 层 1：原文

原样带入，不改一个字（引用编号照旧走 `neutralize_history`）。

### 4.3 层 2：规则截短（`app/memory/layers.py::render_layer2`，纯函数、确定性）

- 用户消息：原文完整保留。
- 助手最终答复：只留开头 `LAYER2_REPLY_CHARS`（默认 60）个字符，被截时尾部加 `…`。
- 助手中间步（带 tool_calls 的 AIMessage）+ 对应工具结果：
  - 工具结果估算 ≤ `LAYER2_TOOL_INLINE_TOKENS`（默认 80）→ 原样保留（连同调用它的 AIMessage）；
  - 更大 → 这一组整体换成一条助手文本 `[tool query_order → ok, 1.2k tokens omitted]` 这种一行标识（工具名 + ok/失败 + 省略量）。
- 同一批消息的渲染只依赖消息内容和配置，不依赖时间 / 随机数（反目标最后一条）。

### 4.4 层 3：分段梗概

- 表 `conversation_summaries`：一段一行、只追加，`seq` 从 1 起，`[from_msg_id, upto_msg_id]` 闭区间。
- 注入：`conversations.summary` 是「最近 `SUMMARY_INJECT_SEGMENTS`（默认 3）段」按 seq 顺序拼成的投影，每次追加新段时在同一事务里重算；拼装时读这一列。投影超过 `SUMMARY_INJECT_MAX_TOKENS`（默认 600）时从最老的段丢起。更老的段留库供复盘。

## 5. 预算（`app/memory/budget.py`）

### 5.1 公式

```
固定开销 = SYSTEM_PROMPT_TOKENS_EST          # 系统提示 + 工具定义（配置估计值，默认 2500；2026-11-20 用户由 1200 改为 2500：改 prompt 后实测系统提示 + agent 实际绑定的工具约 2883 token，2500 时偏差 15%，不触发 20% 的启动 WARNING）
         + RERANK_TOP_K × EVIDENCE_TOKENS_PER_ITEM   # 检索证据（每条默认 250；2026-11-20 用户由 400 改为 250，Task 12 实测每条约 48–93 token）
         + SUMMARY_INJECT_MAX_TOKENS          # 注入梗概上限（默认 600）
         + MAX_OUTPUT_TOKENS                  # 输出预留 Y
         + SAFETY_MARGIN_TOKENS               # 安全余量（默认 950）
单轮峰值 = MAX_USER_INPUT_TOKENS              # 当前这句 X
         + MAX_AGENT_STEPS × TOOL_RESULT_MAX_TOKENS  # ReAct 每步最多一份工具结果
窗口可匀 = MODEL_CONTEXT_WINDOW − 固定开销 − 单轮峰值
稳态需求 = HISTORY_TARGET_TURNS × (X + Y)     # 用上限不用平均
滑窗     = max(0, min(稳态需求, 窗口可匀))
层 1     = int(滑窗 × 0.7)
层 2     = int(滑窗 × 0.3)
```

演示配置核算：固定开销 = 2500 + 5×250 + 600 + 2000 + 950 = 7300；单轮峰值 = 2000 + 3×1200 = 5600；窗口可匀 = 18000 − 7300 − 5600 = **5100**；稳态需求 = 20×4000 = 80000；滑窗 5100，层 1 **3570**，层 2 **1530**。（2026-11-20 用户把两个估计值改为 2500 / 250 后的验收数；原为 6750 → 5650 / 3954 / 1695。）

默认配置（`MODEL_CONTEXT_WINDOW=64000`、X=Y=2000、步数 5、工具结果 1200、`RERANK_TOP_K=10`、`HISTORY_TARGET_TURNS=20`）：固定 = 2500+2500+600+2000+950 = 8550，峰值 = 2000+6000 = 8000，窗口可匀 47450，滑窗 47450，层 1 33215，层 2 14235——二十轮正常对话（含工具结果）装得下，验收 3 不降级不摘要。

### 5.2 「这一轮跑不跑得起来」与「历史能留几轮」分开

`Budget` 数据类同时给出 `turn_peak`（单轮峰值）与 `history`（滑窗），日志分开打。启动自检（lifespan，`budget self-check`）：

- `窗口可匀 < X + Y`（连一轮历史都放不下）→ ERROR `上下文预算不足：滑窗 N < 一轮 X+Y`，服务照常起（不阻止启动，演示要能看到这条）。滑窗归零时同样报。
- 实测系统提示 + 工具 schema token 数与 `SYSTEM_PROMPT_TOKENS_EST` 偏差超过 20% → WARNING。
- 正常 → INFO 打出全部分项和三个数。

### 5.3 两条硬约束

- 输入 ≤ X：`ChatRequest.message` 按统一 token 口径估算超过 `MAX_USER_INPUT_TOKENS` → 422（`message too long`）。
- 输出 ≤ Y：主力 Agent 的模型调用带 `max_tokens=MAX_OUTPUT_TOKENS`。

### 5.4 中文 token 口径（唯一入口 `app/memory/tokens.py::count_tokens`）

- 内部就是 `count_tokens_approximately(messages, chars_per_token=TOKEN_CHARS_PER_TOKEN)`；字符串版 `count_text_tokens(text)` 同一个除数。
- `TOKEN_CHARS_PER_TOKEN` 默认值由校准评估定（§10.2），预期在 1.0–1.5 之间（中文接近 1 字 1 token、英文答复约 4 字符 1 token，本店答复是英文、用户多用中文，混合口径）。
- 全仓库凡是估 token 的地方（分层、预算、Agent 的 `agent_tokens` 兜底计数、`MAX_USER_INPUT_TOKENS` 校验、ch01 `ChatService`）都走这一个入口，不许再直接调 `count_tokens_approximately`。改除数时预算的「每条证据 400」等估计值要一起复核（校准报告里给出）。

### 5.5 旧配置迁移

- 新名：`MAX_AGENT_STEPS`（旧 `AGENT_MAX_STEPS`）、`RERANK_TOP_K`（旧 `KB_RERANK_TOP_K`），旧名作为 pydantic `AliasChoices` 别名继续生效。
- `HISTORY_TOKEN_BUDGET` 废弃：ch01 `ChatService` 改用 `Budget.history`；配置里出现时打一行 WARNING 说明已废弃。

## 6. 每轮的数据流

### 6.1 State 变更（`TurnState`）

- `messages: Annotated[list[AnyMessage], add_messages]`。
- 删掉 `resolve_reference` 里「第一轮把 `messages` 初始化为 `[]` 写回」——有 reducer 后写回会翻倍。
- `log_turn` 返回 `{"messages": turn_messages_with_db_ids}`（只吐新消息）。
- 新增每轮字段（`turn_input` 重置）：`context: dict | None`——本轮拼好的分层视图（`summary`、`layer2: list[msg]`、`layer1: list[msg]`、各层 token 数、锚点值）。
- 历史 checkpoint：不迁移，上 ch07 前清空（§3.5）。`prepare_context` 遇到某轮用户消息的 id 不是整数（残留旧 thread）时直接抛错并打日志提示跑 `make ctx-reset`，不静默猜。

### 6.2 新节点 `prepare_context`（图入口 → `prepare_context` → `resolve_reference` → …）

1. 读 `conversations` 的两个锚点和 `summary` 投影（一次查询）。
2. 按 §4.1 把 State `messages` 分成「已摘要 / 层 2 / 层 1」，层 2 用 `render_layer2` 渲染，各层按统一口径计 token。
3. **层 1 超预算 → 降级**：从层 1 最老的整轮开始挪进层 2，直到层 1 ≤ 预算；`layer1_from_msg_id` 更新为被挪走最后一轮的最后一条消息 id，写回 MySQL；日志 `层1 降级 {old}→{new} 轮数={k} 层1 {before}→{after} token 预算={b}`。层 1 只剩当前未完成的一轮也装不下时不降级（那是单轮峰值的事）。
4. **层 2 超预算 → 触发摘要**：日志 `summary trigger 层2 约 {n} token > 预算 {m} 区间=({upto},{l1from}]`，调 `Summarizer.schedule(conversation_id, upto, l1from)`，**不 await**。本轮照旧带层 2 原（截短）文——宁可多带一轮，不让用户等。
5. 打 `history_ctx`（§9）。
6. 返回 `{"context": ...}`。

### 6.3 消解 / 意图用的历史

`resolve_reference` 和 `classify_intent` 共用一份文本：`摘要行（有梗概时 "Earlier summary: …"）` + 最近 `RESOLVE_HISTORY_TURNS`（现有配置，默认 3）轮的层 1/层 2 视图（沿用 `history_window` 的形态与 500 字截断）。理由：消解是小调用，不必吃满 33K 的滑窗；摘要行负责把「最开始那个订单」这种早期指代救回来（验收 2）。

### 6.4 主力 Agent 拼装（`agent_llm`）

```
[SystemMessage(人设 + 红线)]                         # 每轮一模一样；工具定义由 bind_tools 放在请求的 tools 字段
+ context.layer2（渲染后）
+ context.layer1（原文，neutralize_history）
+ HumanMessage(用户当前这句)                          # turn_messages[0]
+ HumanMessage(本轮材料)                              # 只在有内容时出现；不落库、不进 State
+ turn_messages[1:]                                  # 本轮 ReAct 中间步
```

「本轮材料」按固定小节顺序拼（缺的小节省略）：`Earlier conversation summary` → `Standardized question` → `Refund decision`（ch06 `refund_message` 的正文）→ `Knowledge evidence`（ch06 `evidence_message` 的正文）。ch06 现在这三样各是一条插在历史和用户那句之间的 SystemMessage，本章全部改成这一条 user 消息；系统提示里引用「Knowledge evidence system message」的措辞同步改为「the materials message after the customer's question」。

ch05 的 `trim_history(state["messages"], HISTORY_TOKEN_BUDGET)` 删除，由 `context` 取代。层 1 的最终防线仍用 `trim_messages(strategy="last", start_on="human", max_tokens=层1预算)`（理论篇「层 1 用现成的 trim_messages」）：正常情况下 `prepare_context` 已降级到预算内，它不会再丢东西；只在配置异常时兜底。

## 7. 后台摘要（`app/memory/summarizer.py`）

### 7.1 调度

- `Summarizer.schedule(conversation_id, upto, l1from)`：会话已有在跑任务 → 日志 `summary skip conversation=… reason=running`，返回；否则 `asyncio.create_task(self._run(...))`，任务句柄存在 `self._tasks`（防 GC），完成回调里移除。lifespan 关闭时取消并等待所有任务。
- 任务内：
  1. 日志 `summary start conversation=… 区间=({upto},{l1from}]`。
  2. 再读一次锚点：`summary_upto_msg_id` 已 ≥ `l1from`（别的任务已压过）→ `summary skip reason=covered`。
  3. 从 MySQL 读 `(upto, l1from]` 的消息（表里只有用户消息和最终答复，§3.3），以及最近 `SUMMARY_INJECT_SEGMENTS` 段旧梗概作背景。
  4. 调摘要模型（`SUMMARY_TIMEOUT_SECONDS`，默认 20）。
  5. 校验：输出空 / 超过 `SUMMARY_MAX_CHARS`（默认 800，上限数值同时写进摘要 Prompt）/ 比送进去的原文还长 → `summary failed reason=too_long`，不落库。（2026-11-20 用户改为 500：端到端演示里首批约 14 轮的批次摘要出来 400–1200 字，200 字上限下每次都被拒。）
  5a. **压缩重试**（2026-11-20 用户决定）：首稿非空但超过 `SUMMARY_MAX_CHARS` 时，把首稿交给同一模型压缩一次（`app/prompts/summary.py::COMPRESS_SYSTEM`，上限由 max_chars 格式化；保留订单号 / 手机号 / 型号 / 金额 / 诉求 / 未解决状态，不许新增内容），日志 `summary compress conversation=… chars_before=… chars_after=…`（只有数字）；压缩稿按第 5 步同样校验，仍不合格 → `summary failed reason=too_long`，不落库。评估（`make eval-summary`）走同一函数 `summarize_batch`。（2026-11-20 用户再定：一次压缩只削 20–30%，改为最多压缩 3 轮——每轮压最新稿，合格即停，3 轮后仍超限按 too_long 拒绝；日志每轮一行，带 `round=k`。）（2026-11-20 用户再定：压缩目标定为 `int(SUMMARY_MAX_CHARS × 0.6)`（800 → 480）写进压缩提示，合格线仍是 ≤ `SUMMARY_MAX_CHARS`；日志带 `target=…`。原因：目标贴着上限时模型对略超的稿子原样返回。）
  6. 一个事务：`INSERT conversation_summaries(seq=max+1, from_msg_id=upto 之后第一条, upto_msg_id=l1from, content)`；`UPDATE conversations SET summary_upto_msg_id=l1from, summary=<最近几段投影> WHERE id=… AND (summary_upto_msg_id IS NULL OR summary_upto_msg_id < l1from)`（条件更新防并发回退）；`uk_conv_seq` 冲突视为并发，回滚并 `summary skip reason=race`。
  7. 日志 `summary done conversation=… 第{seq}段 区间=[{from},{upto}] chars={n} latency_ms={t}`；异常 → `summary failed conversation=… reason=… latency_ms=…`（不重试；下一轮层 2 仍超预算就会再触发）。
- 边界推进的是**触发时**的 `l1from`；任务跑的期间层 1 又降级了也不追——那批留给下一次触发。

### 7.2 摘要 Prompt（`app/prompts/summary.py`）

- **2026-11-20 用户改规则**：只记事后查不回来的东西（用户提到的订单号 / 手机号 / 型号、诉求、处理结果或承诺、未解决事项、用户自己说出的金额或数量）；客服用工具查到、可再查的细节（查到的价格金额、物流节点与时间、客服查出的运单号、商品清单）不写，压缩提示同一规则。

- 只提炼事实与诉求：问过哪款商品、报过的订单号 / 手机号、明确诉求、尚未解决的问题。
- 对话里没出现的内容一个字不许编（最关键）；寒暄闲聊不留；越短越好、不超过 `SUMMARY_MAX_CHARS` 字（Prompt 里写明这个数，由 summarizer 的 max_chars 格式化）；用中文写（梗概给模型看，不给用户看）。
- 旧梗概以「Background (already summarized, do not repeat or rewrite)」小节给出，只为让模型理解指代，输出只覆盖新这一批。
- 纯文本输出，不要 JSON。

## 8. 数据库

- `db/init/06_ch07_context.sql`：用户给的第一段 DDL（`summary`、`summary_upto_msg_id`）。
- `db/init/07_ch07_layers.sql`：用户给的第二段 DDL（`layer1_from_msg_id`、`conversation_summaries`）。
- 两个文件都按 ch06 `05_ch06_tickets.sql` 的方式包一层 `information_schema` + `PREPARE` 判断，可重复执行（我的决定：DDL 内容不变，只加幂等外壳）；`make db-migrate-ch07` 依次 apply 两个文件。
- ORM：`Conversation` 加三列；新增 `ConversationSummary` 模型。
- 新仓库方法：`MessageRepository.append_turn` 只写用户消息与最终答复（§3.3），返回 `dict[消息在入参中的下标, db_id]`；`load_range(conversation_id, after_id, upto_id)`；`ConversationRepository.get_context_anchors(...)`、`set_layer1_from(...)`、`list_for_user(user_id)`；`SummaryRepository.append_segment(...)`（含 §7.1 第 6 步的事务）、`recent(conversation_id, n)`。

## 9. 日志（`log/app.log`）

- `configure_app_logging` 增加 `RotatingFileHandler("log/app.log", maxBytes=10MB, backupCount=5, encoding="utf-8")`，目录不存在就建；`log/` 进 `.gitignore`。
- **与 ch02 起「日志不含用户原文」规则的变更**：用户需求明确要求把实际发给模型的上下文原样打进日志，所以 `model_ctx` / `history_ctx` 两行会含用户原文（可能有手机号）。这两行只写 `app.context` logger，其余日志行仍不含原文。
- `history_ctx conversation=… summary=<梗概全文或 -> window_msgs=N tokens≈T` 之后逐条 `  [role] text`（多行写成一条日志记录）。每轮必打，在 `prepare_context` 里，所以走闲聊 / 「其他」兜底、不进 Agent 的轮也有。
- `model_ctx conversation=… step=k summary=<全文> layer2_msgs=a layer1_msgs=b window_msgs=a+b tokens≈T` 之后逐条消息（system 只打前 80 字 + 总 token，不重复打全文；材料消息全文打）。每次 `agent_llm` 调模型前打。
- 级联日志：`budget self-check …`、`层1 降级 …`、`summary trigger / start / done / skip / failed …`（§6.2、§7.1 的格式）。

## 10. 验证

### 10.1 单测（fake LLM、SQLite，沿用 `tests/graph`、`tests/memory` 风格）

- 预算：演示配置 → 5100 / 3570 / 1530（2026-11-20 前为 5650 / 3954 / 1695）；默认配置；窗口太小 → 滑窗 0 + 自检 ERROR；`HISTORY_TARGET_TURNS` 小时取稳态需求。
- 分层：归层规则；整轮不拆；层 2 渲染（用户原文、答复 60 字 + `…`、小工具结果保留、大工具结果一行标识）；同输入两次渲染逐字相同；不变式 `summary_upto ≤ layer1_from`。
- 降级：层 1 超预算挪最老整轮、锚点值正确、最小批次；未超不动（验收 3 的单测版）。
- 触发：层 2 超预算调 `schedule` 且不 await（fake summarizer 记录调用、故意 sleep，断言节点先返回）；单飞跳过；`covered` / `race` 跳过；失败不推进边界；成功后段号递增、投影只含最近 3 段。
- 拼装顺序：system → 层 2 → 层 1 → 当前句 → 材料；梗概 / 证据不在任何 SystemMessage 里；只有一条 SystemMessage；同一 State 两次拼装 system + 层 2 前缀逐字节相同。
- `add_messages`：连续三轮 State `messages` 条数 = 各轮之和（不翻倍），id = DB id；State 完整历史在降级 / 摘要后条数不变。
- token 口径：所有调用点走 `count_tokens`（grep 守卫测试：`app/` 下除 `tokens.py` 外不出现 `count_tokens_approximately`）。
- 接口：`GET /api/conversations?user_id=` 只列本人、新在前、首问预览、`summarized`；`GET /api/conversations/{id}/messages?user_id=` 只回 user / assistant 最终答复、他人会话 404；超长输入 422。

### 10.2 评估（替代 TDD 的 Prompt / 数据任务）

- **token 口径校准**（`evals/token_calibration.py`）：取 ch05/ch06 演示与评估里真实的中英混合多轮上下文若干份，用真实上游 `usage_metadata.input_tokens` 对比字符数，拟合 `TOKEN_CHARS_PER_TOKEN`；报告里同时复核 `EVIDENCE_TOKENS_PER_ITEM`、`SYSTEM_PROMPT_TOKENS_EST` 是否还成立。改除数和改预算估计值同一个提交。
- **摘要评估**（`evals/summary/`）：标注样例 ≥ 12 段对话批次（带订单号、手机号、商品、多诉求、纯寒暄、含旧梗概背景几类），每条标注「必须保留的事实」。指标：必留事实召回率（门槛 ≥ 90%）、编造率（输出里出现的订单号 / 手机号 / 型号不在原文 → 0 容忍）、长度合规（≤ `SUMMARY_MAX_CHARS`（800）字且短于原文，100%）、纯寒暄批次输出极短。
- **回归**：ch05/ch06 已有评估里受拼装改动影响的（证据引用 / 退款判定 / 意图 / 消解）重跑一遍，与 ch06 报告对比不退化。

### 10.3 端到端演示（`scripts/demo_ch07.ps1` + `dev-notes/ch07-demo-output.txt`）

1. 默认配置连聊 22 轮（物流 / 订单 / 商品 / 退款混合，带工具调用）：无降级、无摘要、无报错（验收 1、3）。
2. 演示配置重启，脚本先在第 1–2 轮报订单号和诉求，然后连聊到触发降级 → 摘要 → `summary done 第1段`，再问「最开始那个订单后来怎么说」，答复里出现那个订单号和诉求（验收 2）；验收 4 的判定（2026-11-20 用户改为「该轮继续在跑」）：`summary start` 与 `summary done` 之间有该会话的图节点 / 上下文日志行（该轮在摘要期间照常推进），且该轮 `latency_ms` 不高于本段摘要开始前各轮的最大值（没被拖慢）；`summary done` 与该轮回复谁先谁后不再要求。
3. 摘录 `grep model_ctx` / `grep history_ctx` 片段进 demo 输出。
4. 浏览器：两个会话来回切、历史回载、接着聊（验收 5），截图进 `dev-notes/ch07-assets/`。

## 11. 前端与接口

- `GET /api/conversations?user_id=…` → `[{conversation_id, created_at, updated_at, preview（首条用户消息前 40 字）, summarized: bool}]`，按 `updated_at` 倒序。
- `GET /api/conversations/{id}/messages?user_id=…` → `[{id, role: "user"|"assistant", content, created_at}]`，只含用户消息和助手最终答复（不含工具调用中间步和工具结果）；归属不符 404（与现有 `resolve_conversation` 同一套校验）。
- `index.html`：左侧侧栏（窄屏收成抽屉），列表项显示预览 + 时间 + 「已摘要」小标；点击切换 → 调消息接口回载原文，`conversationId` 切过去继续聊；「New chat」开新会话，旧会话仍在侧栏；当前流式回复进行中禁止切换；侧栏请求失败静默隐藏列表，不影响聊天。回载的历史不恢复旧轮次的按钮 / 订单卡片状态（我的决定：那些是当轮交互）。
- 前端按 ch06 惯例 Vibe Coding，接口用单测守，页面用浏览器验证。

## 12. 配置新增（`.env.example` 第 7 章段落）

`MODEL_CONTEXT_WINDOW=64000`、`MAX_OUTPUT_TOKENS=2000`、`MAX_USER_INPUT_TOKENS=2000`、`MAX_AGENT_STEPS=5`、`TOOL_RESULT_MAX_TOKENS=1200`、`RERANK_TOP_K=10`、`HISTORY_TARGET_TURNS=20`、`SYSTEM_PROMPT_TOKENS_EST=2500`、`EVIDENCE_TOKENS_PER_ITEM=250`、`SUMMARY_INJECT_MAX_TOKENS=600`、`SUMMARY_INJECT_SEGMENTS=3`、`SAFETY_MARGIN_TOKENS=950`、`TOKEN_CHARS_PER_TOKEN=<校准值>`、`LAYER2_REPLY_CHARS=60`、`LAYER2_TOOL_INLINE_TOKENS=80`、`SUMMARY_MAX_CHARS=800`、`SUMMARY_TIMEOUT_SECONDS=20`、`SUMMARY_MODEL=`（空 = `LLM_MODEL`）。（2026-11-20 用户改为 500：端到端演示里首批约 14 轮的批次摘要出来 400–1200 字，200 字上限下每次都被拒。）（2026-11-20 用户再改为 800：保留「丢弃可再查细节」与压缩重试后，真实演示首批（14 轮约 8000 字）摘要仍在 590–715 字。）

`TOOL_RESULT_MAX_TOKENS` 不只是记账：Agent 的工具结果超过它就截断并带 `truncated` 标记（现有 rule 8 已教模型处理），保证单轮峰值的估算是真上限。

## 13. 留给 builder 的

- 层 2 一行标识的确切文案、`…` 字符。
- `prepare_context` 拿 `conversations` 行用一次查询还是复用 runner 已有的会话校验结果。
- 摘要任务的模型实例复用 `get_chat_model(temperature=0)` 还是单独建。
- 评估样例的具体对话内容。

## 14. Builder check 结论（2026-11-19，独立 subagent）

### 已有答案，补进文档

- **DDL 原文**：见附录 A（用户需求里给出的两段，原样采用）。

### 我的决定（builder 可自行定、不改变要做什么）

- **摘要持续失败时层 2 的兜底**：层 2 渲染后超过 `2 × 层2预算` 时，发给模型的副本用 `trim_messages(strategy="last", start_on="human")` 从最老整轮丢到 `2 × 层2预算` 以内，日志 `层2 兜底裁剪 {before}→{after} token`。只裁副本，锚点不动、State 不动；摘要成功后自然不再触发。保证验收 1「token 不爆」不依赖摘要一定成功。
- **`AGENT_TOKEN_BUDGET`**：ch05 的累计 token 闸门在新预算下会在演示配置第 1–2 步就误停。改为默认空 = 派生为 `MAX_AGENT_STEPS × MODEL_CONTEXT_WINDOW`（只防失控，单步上限由窗口预算保证）；显式配置仍生效。
- **工具结果截断到 `TOOL_RESULT_MAX_TOKENS`**：在 `agent_tools` 统一做——工具返回的序列化 JSON 按统一口径超过上限时，截断 `content` 并包成 `{"ok": <原值>, "truncated": true, "partial": "<截断后的原文>"}`，现有 rule 8 已教模型处理 `truncated`。各工具自身的 `max_results` 不动。
- **runner 里按钮回复路径**（建单 / 退款单回复，`runner.py` 两处 `aupdate_state(..., as_node="log_turn")`）：改成 reducer 形态（只写新消息）并同样盖上 DB id。
- **「助手最终答复」** = 无 `tool_calls` 的 assistant 消息；摘要任务、层 2 渲染、历史接口共用这一判定。

## 附录 A：用户给出的 DDL（原样）

```sql
-- ch07 · 会话上下文管理 · 建表 DDL(第一步,共两步)
SET NAMES utf8mb4;

ALTER TABLE conversations
  ADD COLUMN summary             TEXT            NULL COMMENT '最近几段梗概拼成的投影,拼装时跟证据一起挂在用户那句之后' AFTER status,
  ADD COLUMN summary_upto_msg_id BIGINT UNSIGNED NULL COMMENT '摘要已覆盖到哪条消息,滑窗从其后接原文' AFTER summary;

-- ch07 · 分层上下文 · 建表 DDL
SET NAMES utf8mb4;

ALTER TABLE conversations
  ADD COLUMN layer1_from_msg_id BIGINT UNSIGNED NULL
    COMMENT '层1(原文)起点;此 id 之后原样,之前渲染成半压形态'
    AFTER summary_upto_msg_id;

CREATE TABLE IF NOT EXISTS conversation_summaries (
  id              BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  conversation_id BIGINT UNSIGNED NOT NULL,
  seq             INT             NOT NULL COMMENT '第几段,从 1 开始',
  from_msg_id     BIGINT UNSIGNED NOT NULL COMMENT '这段覆盖的消息区间,闭区间',
  upto_msg_id     BIGINT UNSIGNED NOT NULL,
  content         TEXT            NOT NULL,
  created_at      DATETIME        NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uk_conv_seq (conversation_id, seq),
  KEY idx_conv_upto (conversation_id, upto_msg_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='分段摘要,一段一行只追加';
```
