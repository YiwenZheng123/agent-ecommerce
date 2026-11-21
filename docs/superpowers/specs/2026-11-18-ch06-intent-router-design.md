# Ch06 电商智能客服：意图识别与指代消解（分流器正式版）— 设计 Spec

- 日期：2026-11-18
- 前置：Ch05 Workflow 骨架（`docs/superpowers/specs/2026-11-17-ch05-workflow-agent-design.md`）已合入 main
- 理论依据：用户提供的《理论学习：意图识别与指代消解》总结（2026-11-18 对话中粘贴）
- 开发记录：`dev-notes/ch06.md`（每个阶段完成即追记，不许收尾时一次性补）

## 1. 意图与目标

**为什么做**：ch05 的图里 `resolve_reference` 原样透传、`classify_intent` 是最简版，分流只有 4 个出口，「这个能退吗」这种带指代的话既检索不准、也分不对。分流器是 Workflow 里最关键的节点：系统要同时知道「这个」指什么、用户想干什么。本章把指代消解、Query 改写 / 扩写、意图识别、分流做成正式版，并把退款退货 / 售后做成一条确定性子流程（模型只做最后一步「这一单能不能退」的判断）。

**设计原则**（来自理论总结）：识别要细、处理要合——9 类意图标签用于日志统计和按意图算成本，处理路径只有 5 种；意图 → 出口映射表在代码里只存一份，分流和日志都读它。意图识别只回答「用户想干嘛」，缺的信息到执行阶段才补，不能猜、不能编。

### 目标

1. 指代消解 + Query 改写合并为一个 LLM 节点：结合最近几轮历史，把本轮消息改写成脱离上下文也能看懂的完整标准问法；已完整、指代明确的原样透传，不强行改写、不加历史里没有的信息。
2. Query 扩写：只在退款子流程里，把标准问法泛化成 3 条侧重点不同的检索查询（强制 JSON，字段只有 `queries`），连同标准问法一起检索、去重合并、统一精排。扩写只在检索侧现查现用，库里知识只存一份。
3. 意图识别（LLM Prompt 路线，四件套）：9 类选择题 + 强制 JSON `{intent, confidence}` + 边界 few-shot + 「其他」兜底。
4. 分流：9 类 → 5 个出口（§4）。
5. 退款子流程 `refund_flow`：取订单 → 扩写 + 强制检索政策 → 置信度闸 → 主力 Agent 只判「这一单能不能退」→ 能退给「提交退款工单」按钮，不能退说明原因并给转人工 / 建工单。
6. 槽位：缺订单号用 LangGraph `interrupt()` 暂停，前端弹订单卡片点选后 `Command(resume)` 续跑；退款原因不追问，由用户在退款单表单里从固定类目下拉自选；需求澄清留在主力 Agent 里。
7. 前端：聊天流里的可点选订单卡片、退款单表单（**前端用 Vibe Coding 方式做，本 spec 只定接口契约，不定视觉**）。
8. 降级路（配置开关，默认关）：小模型先判 + 置信度，低于阈值才升级大模型重判一次。

### 验收（用户原文）

1. 造一组多轮对话用例，用户从问物流切到要退款再聊回物流，每一轮意图都判对、指代都补全对。
2. 意图输出的 JSON 稳定可解析，拿不准的怪问题落到「其他」。
3. 问「这个能退吗」，能看到先补全指代、再走退款子流程拿订单和政策。
4. 浏览器里不带订单号问退款，聊天页弹出订单选择器，点选后子流程接着走完。

### 非目标

- 微调小模型 / BERT 做意图分类；检索式意图识别、两级分类（几百个意图的场景）。
- 跨会话记忆；上下文管理策略升级（下一章）。
- 新的业务工具（`query_order` 等 ch02 工具签名与行为不改）。
- 真实退款系统对接（退款工单只落 `tickets` 表）。
- 入库侧的问法泛化。

### 反目标（技术上能跑也算失败）

- 缺订单号时模型猜一个订单号，或从历史里「编」出订单号去查。
- 后端在任何路径下自动提交退款工单、自动建单或自动转人工。
- 退款子流程里由模型决定「要不要查订单 / 要不要检索」（这两步必须是确定性的代码）。
- 指代消解给完整问题加进了历史里没有的实体 / 型号 / 订单号。
- 扩写编造型号、参数，或把不同实体混进查询。
- 「其他」类 / 闲聊花了模型调用（消解 + 意图识别那两次除外）。
- 意图 → 出口映射在代码里出现第二份。
- 续跑接口能用别人的订单、或在没有待续跑中断时被调用成功。

## 2. 约束

- 技术选型定死：LangGraph（`interrupt()` / `Command(resume=...)` + 现有 `AsyncSqliteSaver`）、无新增组件、延用现有聊天上游（`LLM_*` 配置）。实现中发现矛盾或走不通，停下来问用户，不得自行换方案。
- 涉及 LangGraph / LangChain / FastAPI / SQLAlchemy 的用法，动手前先用 Context7 查最新文档。已核对（2026-11-18）：
  - `interrupt(value)` 暂停；同一 `thread_id` 用 `Command(resume=x)` 续跑，`x` 成为 `interrupt()` 的返回值；**续跑时被中断的节点从头重新执行**，`interrupt()` 之前的代码会再跑一遍。
  - 在已有 thread 上传普通 dict 输入 = 从入口重新开始（ch05 runner 已依赖这一点）；`Command(update=...)` 单独传会被当作续跑，不能用来开新一轮。
  - 待续跑的中断可从 `aget_state()` 的快照（`next` 非空、`tasks[*].interrupts`）读出。
- 复用：ch05 主图 / Agent 子图 / runner / `log_turn` / 选项机制；ch04 `RetrievalPipeline`、`number_evidence`、闸门阈值 `KB_RERANK_MIN_SCORE=0.05`；ch02 `ToolRegistry.execute`、`TicketRepository`、`owns_order`。
- 不破坏：ch05 验收的 5 条行为（政策走检索、Agent 多步、投诉双按钮、闲聊固定话术、多步 ReAct）仍然成立（政策类那条见 §4 的出口变化）；ch03 挖掘读 MySQL `messages`，每轮照写。
- 流程：全程 Superpowers；产出不是可单测代码的任务（纯 Prompt、评估数据）把 TDD 换成「拿标注样例 / 评估集跑一遍」；**前端用 Vibe Coding，不套 brainstorm / TDD / code review**。

## 3. 方案（Approaches）

订单选择器的「暂停 → 点选 → 续跑」两种做法：

| 方案 | 做法 | 取舍 |
|---|---|---|
| **A（选定）** | 子流程节点里调 `interrupt()`，图状态存进 `AsyncSqliteSaver`，SSE 发订单卡片；前端点选调续跑接口，`Command(resume={"order_id": ...})` 从断点接着跑，消解和意图识别不重跑 | 与理论总结一致；续跑不会重新识别意图而跑偏；代价是 runner 要分「新消息 / 续跑」两条入口并做校验 |
| B | 不暂停，本轮结束发卡片；点选后前端代发一句「订单 1003」，整图从头再跑 | runner 不用改；但每次点选都重做消解和意图识别，「1003」这种短回答可能被判成别的意图——等于又让模型猜，违背「不能猜」 |

用户 2026-11-18 选 A。

其他已与用户定下的决定：

- 泛政策问题（「你们退货政策是什么」，没指向具体订单）也进退款子流程，**订单卡片里多一个「只是问问政策」选项**，点了就跳过取订单，只检索政策作通用回答（用户 2026-11-18 选 A；否决「让模型判断有没有指向订单」和「泛政策归回商品咨询」）。
- 意图 9 类，含「人工」；边界：**只是发泄不满算投诉，明确提出要转人工 / 建单算人工**（用户 2026-11-18 原话）。
- 退款单复用 `tickets`（「售后」类型），加两列可空字段 `order_id`、`refund_reason`（用户 2026-11-18 定「退款单复用 tickets」；加列是我的提议）。

## 4. 意图体系与分流

### 4.1 9 类意图（英文值 / 中文名）

`logistics` 物流、`order` 订单、`product_inquiry` 商品咨询、`refund_return` 退款退货、`after_sales` 售后、`complaint` 投诉、`human` 人工、`chitchat` 闲聊、`other` 其他（兜底）。

### 4.2 出口映射（代码里只存一份：`app/graph/state.py` 的 `ROUTE_OF`）

| 出口 | 意图 | 流程 | 规矩 |
|---|---|---|---|
| `knowledge` | `product_inquiry` | 强制检索 → 置信度闸 → Agent 作答 | 证据不够就不答（同 ch05） |
| `refund_flow` | `refund_return`、`after_sales` | §6 确定性子流程 | 模型只做最后一个判断 |
| `business` | `logistics`、`order`、`human` | Agent 自己调工具 | `human` 由 Agent 调 `offer_human_options` |
| `fallback_script` | `chitchat`、`other` | 固定话术 | 不进 Agent，零成本 |
| `escalate` | `complaint` | 安抚 + 转人工 / 建工单按钮（同 ch05 complaint） | 不交给模型 |

- 条件边函数叫 `route_by_intent(state)`，只读 `ROUTE_OF`；`log_turn` 汇总日志里的 `route` 也来自同一张表。
- `fallback_script` 一个节点按意图选话术：`chitchat` → ch05 闲聊话术；`other` → 新的「没听懂」话术（§9），都不附选项。
- 意图识别失败（超时、非法 JSON、枚举外的值）→ `other`（ch05 是 `unknown → business`，本章改掉；我的决定，理由：理论总结「宁可归兜底，不硬贴标签」，且识别失败时进 Agent 会花一次生成调用）。日志另记 `intent_error=<类型名>` 以便区分「模型判 other」和「识别失败」。
- `confidence < INTENT_MIN_CONFIDENCE`（默认 0.6，评估时校准）→ 改判 `other`，日志保留原始 intent 与 confidence。
- **与 ch05 的行为变化**：`refund_return` 从 `knowledge` 移到 `refund_flow`；`after_sales` 从 `business` 移到 `refund_flow`；ch05 的 `chitchat_reply` / `complaint_reply` 节点并入 / 改名为 `fallback_script` / `escalate`。ch05 验收 1「问政策类问题日志里看到强制检索」：店铺通用政策（运费等）仍走 `knowledge`；退货政策改走 `refund_flow`，同样有强制检索节点。

### 4.3 意图识别（`classify_intent`）

- 输入：消解后的标准问法 `resolved_message` + 最近历史摘录（§5 同一份历史窗口）。不再单独传 `prev_ai_message`（被历史窗口覆盖；用来接住「Agent 追问 → 用户只回 1001」）。
- Prompt 四件套（`app/prompts/intent.py` 重写）：
  1. 把 9 类列成选择题，每类一句定义 + 归类边界（沿用 ch05 已校准的边界：商品价格 / 库存归 `order`；店铺通用政策归 `product_inquiry`；**具体订单的退款 / 退货 / 换货 / 维修 / 质量问题归 `after_sales`，退款退货政策与流程归 `refund_return`**；投诉 vs 人工按用户原话）。
  2. 强制 JSON：`{"intent": "<9 类之一>", "confidence": <0~1 浮点>}`，用 `with_structured_output`（沿用 `LLM_STRUCTURED_OUTPUT_METHOD`），`temperature=0`，超时 `INTENT_TIMEOUT_SECONDS`。
  3. 边界 few-shot（每条一行，不少于 8 条）：「这个还能退吗」（无订单上下文）→ `refund_return`（不是 `product_inquiry`）；「Can the item in order 1003 be returned?」→ `after_sales`；「订单 1003 的退款到哪了」→ `after_sales`；「我要投诉你们太烂了」→ `complaint`；「帮我转人工」/「给我建个工单」→ `human`；「气死了，给我找个真人」→ `human`（明确提出要人工）；运费问题 → `product_inquiry`；追问后短回答「1003」→ 跟随被追问的意图；「你们老板几岁」这类怪问题 → `other`。
  4. 「其他」兜底：明确写「拿不准、不属于任何一类、或问题与购物无关又不是寒暄」就选 `other`，不要硬塞进业务意图；`chitchat` 只含寒暄、感谢、告别、问助手本身。
- **标注规则（我的决定）**：意图按**消解后的问法**判——消解后问句里指向具体订单（含订单号）的退款 / 退货 / 换货 / 维修 → `after_sales`；没指向具体订单 → `refund_return`。两者出口相同，这条规则只为评估标签一致。
- 返回 `(intent, confidence)`；任何异常 → `("other", 0.0)` + `intent_error`，不抛、不记用户原文（沿用 ch05）。

### 4.4 降级路（配置开关，默认关）

- `INTENT_CASCADE_ENABLED=false`、`INTENT_SMALL_MODEL=`（同一上游 `LLM_BASE_URL` / key 下的另一个模型名）、`INTENT_ESCALATE_CONFIDENCE=0.8`。
- 开启时：先用小模型跑同一 prompt；`confidence >= INTENT_ESCALATE_CONFIDENCE` 直接采用，否则用大模型重判一次并以大模型结果为准；日志记 `intent_model=small|large`。小模型失败 → 直接走大模型。
- 默认关闭，本章验收和评估都用大模型；单测覆盖级联逻辑（fake 模型）。开关打开后的准确率不在本章验收范围（成本吃紧时再评）。

## 5. 指代消解 + 改写（`resolve_reference`）

- 一次 LLM 调用（`app/prompts/resolve.py` 新建），输入：最近历史窗口 + 本轮用户消息；输出 JSON `{"standard_question": "..."}`，`temperature=0`，超时 `RESOLVE_TIMEOUT_SECONDS=8`。
- 历史窗口：从 checkpoint `messages` 取最近 `RESOLVE_HISTORY_TURNS=3` 轮的用户消息和**最终**助手回复文本（不含 tool 消息、tool_calls 中间消息；助手回复去掉引用角标 `[n]`，复用 ch04 `neutralize_history` 的处理），每条截断到 500 字。
- Prompt 规则：
  - 把代词 / 省略（「它」「这个」「那单」「刚才那个」）补成历史里出现过的具体实体（商品名、订单号）；历史里找不到所指 → 保留原话，不猜。
  - 同时把口语模糊问法归一成标准问法（吸收 ch04 `REWRITE_PROMPT` 的规则：保留型号 / 数字原样，多问题合并为一句，去情绪和寒暄，用店铺标准词汇）。
  - 问题本身已完整、指代明确 → 原样（或仅做最小规范化）返回；不得添加历史里没有的信息。
  - 输出英文（与 ch04 检索库和改写一致）；用户原文语言不限。
  - 不回答问题。
- 失败 / 超时 / 空结果 / 超过 300 字 → `resolved_message = user_message`，日志记 `resolve_error=<类型名>`。
- 后续使用：意图识别、检索、Agent 都用 `resolved_message`；Agent 的历史里本轮 Human 消息仍是用户原话（写库也是原话）。Agent 通过一条系统消息拿到标准问法：`Standardized question for this turn: ...`（仅当与原话不同时加；所有进 Agent 的出口都加，我的决定），ch05 `business` 路径的单测需回归。
- **检索侧不再二次改写**：消解成功时调 `pipeline.run(..., rewrite=False)`；消解失败（回落原话）时 `rewrite=True` 让 ch04 改写兜底。ch04 的 `build_rewriter` / `REWRITE_PROMPT` 保留（评估脚本还在用）。

## 6. 退款子流程 `refund_flow`

### 6.1 节点

```
route ─refund_flow→ extract_order ─有订单号→ fetch_order ─找到→ expand_query → retrieve_multi → confidence_gate ─strong→ refund_agent ─→ log_turn
                         │                       └─找不到/非本人→ pick_order(interrupt)
                         └─无订单号→ pick_order(interrupt) ─选了订单→ fetch_order
                                                          └─只问政策→ expand_query（order=None）
                                                                     confidence_gate ─weak→ fallback_reply（同 ch05）
```

- `extract_order`（确定性）：只从 `resolved_message` 里用正则 `(?<!\d)\d{4,12}(?!\d)` 取订单号（不用 `\b`：Unicode 下汉字算 `\w`，「订单1003能退吗」会匹配不到）（消解节点会把历史里的订单号带进完整问句；不读模型输出的其他字段，不从历史里另行搜索）。取到多个时取第一个。
  - **2026-11-20 用户决定（「A 无订单号直接查政策」）**：没取到订单号（或取到的被判为编造）时，`refund_return`（退款 / 退货 / 换货的通用政策问题）不出订单卡片，直接 `order_lookup="policy_only"` → `expand_query`，等同用户点了「只是问问政策」；`after_sales` 没有订单号仍进 `pick_order`。客户说了订单号但查不到（`not_found`）仍出卡片，两类意图一样。
- `pick_order`（`interrupt`）：
  - 节点体内**`interrupt()` 之前不做任何有副作用的事**（续跑时节点会从头重跑）。中断值：`{"kind": "order_picker", "orders": [...], "allow_policy_only": true, "reason": "missing" | "not_found"}`，`orders` 是当前用户名下订单的摘要列表（§6.3），最近的在前，最多 10 条。
  - 续跑值：`{"order_id": "<str>"}` 或 `{"order_id": null}`（只问政策）。节点再次校验：`order_id` 必须在本次中断给出的 `orders` 里（因而也必然属于该用户），否则拒绝（续跑接口先拦，§8.2；节点里再兜一次底：抛错 → error 事件）。
  - 订单卡片事件由 runner 在流结束后从快照的中断值转发（§8.1），**不在节点里 `emit`**（否则续跑重跑节点会重复发卡片）。
- `fetch_order`（确定性）：通过 `ToolRegistry.execute` 调 ch02 `query_order(order_id)`（带 `user_id` 注入，复用归属校验），结果写 State `order`（订单摘要 dict）。`found=false`（不存在或非本人，两者回复相同）→ 进 `pick_order`（`reason="not_found"`）。同一轮里 `not_found` 最多触发一次 picker；用户从卡片选的订单一定能找到。
- `expand_query`（LLM，§7）：输入 `resolved_message` +（有订单时）订单里的商品名，输出 3 条查询。
- `retrieve_multi`：`pipeline.run_many(resolved_message, queries)`（§7.2），产物同 ch05 `retrieve`（`citations`、`standard_question`、`top_score`、`retrieval_status`）。检索后端故障 → error 事件、不入池（同 ch05）。
- `confidence_gate`：复用 ch05 节点（strong → `refund_agent`；weak → `fallback_reply`，入低置信度池）。
- `refund_agent`：复用 ch05 Agent 子图（同一个编译后的子图作为第二个节点挂载，或同一子图按 State 里的 `route` 切换提示词与工具集——builder 定），差异：
  - 系统提示词额外加「Refund decision」段：有订单时，给出订单摘要系统消息（订单号、状态、下单时间、商品、金额；不含手机号）+ 证据系统消息；任务是**只依据订单数据和政策证据判断这一单能不能退 / 换 / 修**（问的不是资格时判 `not_applicable`），必须调用一次 `record_refund_verdict`，再向客户说明结论和理由（政策引用标 `[n]`）。不得承诺金额 / 到账时间（沿用 ch05 权限边界）。
  - 无订单（只问政策）：只回答通用政策，不调 `record_refund_verdict`（调了也忽略），不给退款按钮。
  - 工具集：ch05 的 `query_order`、`query_logistics`、`query_product`、`offer_human_options` + 新控制工具 `record_refund_verdict`（只写 State，不碰数据库）。

### 6.2 `record_refund_verdict` 与按钮

- 参数：`decision: "eligible" | "not_eligible" | "not_applicable"`、`reason: str`（1–300 字，给客户看的理由摘要；日志汇总的 `verdict=` 只记 decision，不记 reason）。
- `not_applicable`（用户 2026-11-18 选定）：客户这次问的不是「能不能退 / 换 / 修」的资格，例如查某单退款进度、问换货怎么寄、报修进度。Agent 照常用订单数据和工具作答，需要时自己调 `offer_human_options`。
- 写 State：`refund_verdict = {"order_id", "decision", "reason"}`（`order_id` 取 State 里已取到的订单，**不接受模型传入订单号**）。
- 回到主图后 `refund_agent` 之后的确定性收尾（可放在 `log_turn` 之前的一个小节点 `refund_options`，builder 定）：
  - `eligible` → `human_options = ["refund"]`，`refund_draft = {"order_id"}`。
  - `not_eligible` → `human_options = ["human", "ticket"]`，`ticket_draft = {"ticket_type": "after_sales", "description": <订单号 + reason>}`。
  - `not_applicable` → 不给退款按钮；选项采用 Agent 自己 `offer_human_options` 的结果（没调就没有选项）。
  - 有订单但模型没调 `record_refund_verdict`（或调了但参数非法且没纠正）→ 不给退款按钮；给 `["human", "ticket"]`（after_sales）兜底；日志 `verdict=missing`。
  - `eligible` / `not_eligible` / missing 时，若 Agent 自己调了 `offer_human_options`，以确定性收尾的结果为准（refund_flow 里的选项由代码决定）。
- 选项顺序固定：`refund`、`human`、`ticket`（`HUMAN_OPTIONS_ORDER` 扩展）。选项仍只对产生它的那一轮有效（ch05 规则），下一轮入口重置 `refund_verdict` / `refund_draft`。

### 6.3 订单列表

- `app/tools/mock_data.py` 新增 `list_orders_for(user_id) -> list[MockOrder]`：按 `owns_order` 过滤，按 `created_at` 倒序。共享演示订单 1001–1010 对任何用户都可见（沿用 ch02 归属规则）。
- 订单摘要（卡片与续跑校验共用，`app/graph/refund.py` 或类似位置）：`{"order_id", "status", "created_at", "total_amount", "items": [{"name", "quantity"}]}`，不含手机号。
- 不新增 Agent 工具；这是 runner / 节点直接调用的数据函数。

## 7. Query 扩写与多查询检索

### 7.1 扩写（`app/prompts/expand.py`、`app/knowledge/query.py` 新增 `build_expander`）

- 输入标准问法（+ 订单商品名作为实体提示），输出 JSON `{"queries": ["...", "...", "..."]}`，正好 3 条（多了截断、少于 1 条视为失败），`temperature=0.3`，超时 `EXPAND_TIMEOUT_SECONDS=8`。
- 规则：侧重点不同（例如：退货条件 / 时限 / 运费由谁出 / 退款到账方式 / 拆封与质量问题的区别）；**实体保持一致**——型号、商品名、数字原样，不编造型号或参数，不引入问句里没有的商品；英文；每条一句。
- 失败 / 超时 → 只用标准问法检索（日志 `expand_error=`），不算故障。
- 只在 `refund_flow` 用；`knowledge` 出口（商品咨询）不扩写。

### 7.2 `RetrievalPipeline.run_many(standard_question, queries, *, strategy="hybrid_rerank")`

- 对 `[standard_question, *queries]` 每条做 ch04 同款召回（同义词扩展 + hybrid，`rewrite=False`），并发跑（`asyncio.gather` + `to_thread`）。
- 合并：按 `chunk_id` 去重（保留各路最高的召回分），过 MySQL `done` 过滤；**用 `standard_question` 对合并后的全集统一 rerank 一次**，取 `rerank_top_k`，闸门判定与 `run()` 完全一致（阈值仍是 0.05，不为扩写重新校准）。
- 空库判定、`KnowledgeEmptyError` 与 `run()` 一致。
- 返回 `PipelineResult`（`standard_question` 为传入的标准问法；新增可选字段 `queries` 记录实际用于检索的查询，供日志 / 评估）。

## 8. Runner、接口与 SSE 契约

### 8.1 SSE 新事件

| 事件 | 何时 | 载荷 |
|---|---|---|
| `order_picker` | 本轮图在 `pick_order` 中断时，流末尾（`done` 之前） | 中断值：`{"orders": [...], "allow_policy_only": true, "reason": "missing"|"not_found"}` |
| `options` | 同 ch05，选项集合扩展为 ⊆ `["refund","human","ticket"]` | `{"options": [...]}` |

- 中断时流照常以 `done` 结束（前端据此知道本轮暂停而非出错）；`done` 载荷加 `"paused": true`。
- 中断时 `log_turn` 没跑，本轮不写 MySQL、不进 `messages`（同 ch05「只有 log_turn 写历史」）；续跑走完后由 `log_turn` 一次性写入整轮（用户原话 + 最终回复）。

### 8.2 续跑接口

- `POST /api/chat/resume`（SSE，与 `/api/chat/stream` 同一套事件），请求体 `{"conversation_id", "user_id", "order_id": "<str>|null"}`。
- 校验（顺序）：会话归属（`get_owned`，否则 404）→ 快照里存在 `pick_order` 的待续跑中断（否则 409 `No order selection is pending for this conversation.`）→ `order_id` 为 null 或在中断值的 `orders` 里（否则 422）。
- 通过后 `astream(Command(resume={"order_id": ...}), config, ...)`，与 `stream_turn` 共用同一把会话锁和事件转发逻辑。
- 用户不点卡片而直接发新消息：`stream_turn` 照 ch05 从入口开新一轮，旧中断作废（`aget_state` 之后传普通 dict 输入即可）；被放弃的那一轮不写历史（我的决定；代价：被放弃轮次的原话不进下一轮消解的历史窗口，可接受）。

### 8.3 退款工单接口

- `POST /api/conversations/{conversation_id}/refund-tickets`，请求体 `{"user_id", "reason": "<类目>", "note": "<可选，≤500 字>"}`。
- 退款原因固定类目（英文，前端下拉，后端校验枚举）：`changed_mind` Changed my mind、`defective` Defective or damaged、`wrong_item` Wrong item or not as described、`missing_parts` Missing parts、`late_delivery` Arrived too late、`other` Other。
- 校验：会话归属（404）→ 快照无未完成运行，且 `human_options` 含 `refund`、`refund_draft` 存在（否则 409 `No refund option is available for this conversation.`）→ `reason` 在枚举内（422，FastAPI 校验）。
- 写库：`TicketRepository.create(conversation_id, description, TicketType.after_sales, order_id=..., refund_reason=...)`（仓储加两个可选关键字参数；**ch02 `create_ticket` 工具签名不改**）。`description` = `Refund request for order {order_id}. Reason: {label}. Note: {note}`。每日上限、会话标 `escalated` 沿用原有行为。**去重（我的决定）**：ch02 的 existing 判断在工具里（按会话 + 类型），退款接口自己做——同会话、同 `order_id`、`refund_reason` 非空的待处理工单 → 返回 existing；退款工单与普通售后工单互不去重，同会话不同订单可各提一单。ch05「建工单」按钮的去重查询排除 `refund_reason` 非空的行（否则先提了退款单，再点普通售后工单会被吞掉）。
- 成功后同 ch05 建单：写一条助手消息（`A refund ticket {ticket_no} has been submitted for order {order_id}.` / existing 文案）进 MySQL 和 checkpoint，清掉 `human_options` / `refund_draft`。返回 `{"ticket_no", "existing"}`；数据库不可用 503。
- ch05 的「建工单」按钮接口不变（`ticket` 选项 + `ticket_draft`）。

### 8.4 数据库

- `tickets` 加列：`order_id VARCHAR(12) NULL`、`refund_reason VARCHAR(32) NULL`（ORM 模型同步，SQLite 测试库由 ORM 建表）。
- 新文件 `db/init/05_ch06_tickets.sql`：`ALTER TABLE tickets ADD COLUMN ...`。新数据卷时按文件名顺序自动执行；已有库用 `make db-migrate-ch06`（对运行中的 MySQL 容器执行同一文件）。ALTER 需可重复执行失败时给出可读提示（builder 定写法，例如先查 `information_schema`）。

## 9. 话术（英文，`app/prompts/scripts.py`）

- 其他（`other`）：`Sorry, I'm not sure I understood that. I can help with orders, shipping, returns and refunds, and product questions. Could you tell me a bit more about what you need?`
- 订单卡片标题（前端用，后端不发文案）与「只是问问政策」按钮文案由前端定。
- 退款工单成功 / existing 文案见 §8.3。其他沿用 ch05。

## 10. State 变更（`TurnState`）

新增每轮字段（`turn_input` 一并重置）：`intent_confidence: float | None`、`intent_error: str | None`、`resolve_error: str | None`、`history_window: list[dict]`（消解 / 意图共用的摘录，可选，builder 定是否入 State）、`order_id: str | None`、`order: dict | None`、`order_lookup: str | None`（`"missing" | "not_found" | "found" | "policy_only"`）、`queries: list[str]`、`refund_verdict: dict | None`、`refund_draft: dict | None`。`prev_ai_message` 删除（被历史窗口取代）。

`log_turn` 汇总日志新增：`confidence=`、`intent_error=`、`resolve_error=`、`order_lookup=`、`queries=<条数>`、`verdict=eligible|not_eligible|not_applicable|missing|-`。仍不打印用户原文、订单内容、工具结果。

## 11. 配置新增（`.env.example` 第 6 章段落）

`RESOLVE_TIMEOUT_SECONDS=8`、`RESOLVE_HISTORY_TURNS=3`、`INTENT_MIN_CONFIDENCE=0.6`、`INTENT_CASCADE_ENABLED=false`、`INTENT_SMALL_MODEL=`、`INTENT_ESCALATE_CONFIDENCE=0.8`、`EXPAND_TIMEOUT_SECONDS=8`、`EXPAND_QUERY_COUNT=3`。

## 12. 验证

### 12.1 单测（fake LLM / fake pipeline / SQLite，沿用 ch05 `tests/graph` 风格）

- 消解：成功用改写结果；失败 / 超长回落原话且 `rewrite=True`；历史窗口只取最终回复、去角标、限轮数。
- 意图：9 类各自到预期出口（读 `ROUTE_OF`）；低置信度改判 `other`；异常 → `other` + `intent_error`；级联：小模型高置信直接用、低置信升级、小模型失败走大模型。
- 映射表唯一：分流与日志都从 `ROUTE_OF` 取（测试断言 `route_by_intent` 对每个意图的返回等于 `ROUTE_OF`）。
- refund_flow：有订单号直达；无订单号 → 中断且快照里有 picker 值；续跑选订单 → 走完且只在最后写一次 MySQL；续跑 `null` → 只问政策、无退款按钮；`not_found` → picker；续跑时 `pick_order` 重跑不重复发卡片；`fetch_order` / `retrieve_multi` 是确定性调用（fake model 断言子流程里模型只在扩写和 Agent 处被调用）；verdict eligible / not_eligible / not_applicable / missing 四种选项（not_applicable 无退款按钮、沿用 Agent 自己的选项）。
- run_many：多路去重、统一 rerank 一次、闸门判定与 `run()` 一致、扩写失败只用标准问法。
- 接口：续跑 404 / 409 / 422 / 成功；新消息作废旧中断；退款工单 409（无选项、过期选项）/ 422（非法类目）/ 成功写 `order_id`、`refund_reason` / existing。
- fallback_script / escalate 零生成调用（消解 + 意图之外）。

### 12.2 评估（替代 TDD 的 Prompt / 数据任务）

- `evals/intent_cases.jsonl` 重标为 9 类（**单独量意图**：`message` 写成已消解的问法，不经过消解节点；端到端由 `dialogue_cases` 量，我的决定）：每类 ≥10 条，共 ≥100 条，约 20% 中文；新增 `human` ≥10 条（含「气死了给我找真人」这类投诉 / 人工边界）、`other` ≥10 条（怪问题）；输入改为 `{message, history}`（history 为最近几轮摘录）。目标：总体准确率 ≥ 90%；`complaint`、`human` 召回 = 100%；`other` 精确率 ≥ 90%（不把业务问题打成其他）；JSON 解析成功率 100%。报告 `evals/reports/intent-*.md`，含按 confidence 分桶的准确率，用来校准 `INTENT_MIN_CONFIDENCE`。
- `evals/resolve_cases.jsonl`（新，≥30 条）：带历史的指代句（期望补出的实体 `must_contain`）、已完整的句子（期望不改写语义、`must_not_contain` 历史里的其他实体）、历史里找不到所指的句子（不猜）。`make eval-resolve` 规则打分，目标：补全正确率 ≥ 90%，透传句「无中生有」= 0。
- `evals/dialogue_cases.jsonl`（新，验收 1）：≥3 段多轮对话，每段 ≥5 轮，覆盖「物流 → 要退款（含「这个能退吗」）→ 聊回物流」，逐轮标注期望 intent 和 `must_contain`。`make eval-dialogue` 逐轮跑消解 + 意图（历史用标注的上一轮回复，不调 Agent），目标：每一轮都判对、补对（100%）。
- 扩写效果：在 `evals/rag_cases.jsonl` 里退款 / 售后相关用例上，对比 `run` 与 `run_many` 的召回（Recall@k、Hit@1），报告写 dev-notes；不设硬门槛，但扩写不得让 Hit@1 下降。
- 达不到目标就改 prompt 重跑，并在 dev-notes 记录每一轮。

### 12.3 端到端演示

- `scripts/demo_ch06.ps1`：验收 2（怪问题 → `other`）、验收 3（两轮：先「订单 1003 买了什么」，再「这个能退吗」→ 日志可见 `resolve_reference` 补全出 1003 与商品、`route=refund_flow`、`fetch_order`、`expand_query`、`retrieve_multi`），以及一个带订单号的退款完整流（真实上游 + MySQL + Milvus + GPU），输出存 `dev-notes/ch06-demo-output.txt`。
- 验收 4：浏览器实测（不带订单号问退款 → 订单卡片 → 点选 → 子流程走完 → 能退时退款单表单提交成功），截图存 `dev-notes/ch06-assets/`。

## 13. 前端（Vibe Coding，只定契约）

- 收到 `order_picker`：在聊天流里渲染可点选的订单卡片（订单号、状态、日期、商品、金额）+「只是问问政策」入口；点选后调 `/api/chat/resume`，按普通流渲染后续事件；卡片置为已选、禁用。用户改为直接发消息时，未点的卡片禁用（同 ch05 选项过期规则）。
- 收到 `options` 含 `refund`：渲染「Submit a refund ticket」按钮，点开表单（原因下拉 = §8.3 六个类目，备注可选），提交调退款工单接口，显示结果；`human` / `ticket` 沿用 ch05。
- 视觉与交互细节由用户在实现时描述、我按描述改。

## 14. 留给 builder 的

- 文件划分（建议：`app/graph/resolve.py`、`app/graph/intent.py` 重写、`app/graph/refund.py` 放子流程节点与订单摘要、`app/prompts/resolve.py` / `expand.py`）、函数命名。
- `refund_agent` 用同一个 Agent 子图按 State 切换，还是编译第二个实例。
- `refund_options` 收尾放在独立节点还是 Agent 子图出口。
- 历史窗口是否入 State。
- ALTER 脚本的幂等写法。
- 话术措辞微调（含义不变）。
