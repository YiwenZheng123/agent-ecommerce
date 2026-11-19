# Ch07 会话上下文分层管理 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 ch01 的「最近 N 轮 + 写死 2000 token」滑窗换成三层上下文（层 1 原文 / 层 2 规则截短 / 层 3 后台分段梗概），预算从模型窗口倒推，每轮发给模型的上下文可在 `log/app.log` 里 grep 到，前端加多会话侧栏。

**Architecture:** State `messages` 挂 `add_messages`，`log_turn` 只吐新消息并盖上 MySQL id；图入口新增 `prepare_context` 节点，按 `conversations` 的两个锚点把 State 历史切三层、超预算就同步挪锚点（降级）或 `asyncio.create_task` 起后台摘要；主力 Agent 按「system → 层 2 → 层 1 → 当前句 → 本轮材料（user）」拼装。预算、token 口径、分层渲染都是 `app/memory/` 下的纯函数。

**Tech Stack:** LangGraph 1.2.22（`add_messages`、`AsyncSqliteSaver`）、langchain-core 1.8.0（`trim_messages`、`count_tokens_approximately`）、FastAPI、SQLAlchemy 2.1 async、MySQL 8 / 测试用 SQLite、pydantic-settings。

**Spec:** `docs/superpowers/specs/2026-11-19-ch07-context-layers-design.md`（执行者两份都读；§ 编号指 spec）

## Global Constraints

- 技术选型定死：LangGraph State（`add_messages` + checkpoint）+ LangChain `trim_messages` + MySQL（`conversations` / `messages` / `conversation_summaries`）；走不通停下来问用户，不得换方案。
- 动手用到 FastAPI / SQLAlchemy / LangChain / LangGraph / pydantic-settings 的接口前，先用 Context7 查现行文档，结论写进该任务的 dev-notes 段。
- 每个任务完成后在 `dev-notes/ch07.md` 追加一段（用户关键原话 / 关键产出含提交号 / 用户拒绝或纠偏 / 翻车与返工），与代码同一个提交或紧随其后的提交；不许收尾时一次性补。
- token 估算全仓库只走 `app/memory/tokens.py`（§5.4）；`app/` 下除该文件外不得出现 `count_tokens_approximately`。
- 梗概、标准问法、退款订单信息、检索证据都不得进任何 SystemMessage；每次发给主力模型的消息里恰好一条 SystemMessage（§6.4）。
- `messages` 表只写用户消息和助手最终答复（无 tool_calls 的 assistant）（§3.3）。
- 演示配置 `MODEL_CONTEXT_WINDOW=18000 MAX_OUTPUT_TOKENS=2000 MAX_USER_INPUT_TOKENS=2000 MAX_AGENT_STEPS=3 TOOL_RESULT_MAX_TOKENS=1200 RERANK_TOP_K=5` 必须算出滑窗 5650、层 1 3954、层 2 1695。
- 日志除 `model_ctx` / `history_ctx`（写 `app.context` logger）外不含用户原文。
- 测试命令：`uv run pytest -q`（全量须绿；ch05 已知偶发的 `test_latency_from_turn_started` 计时抖动除外，出现时重跑确认）。
- 层边界、日志关键字（`层1 降级`、`summary trigger`、`summary start`、`summary done 第N段`、`summary skip`、`summary failed`、`层2 兜底裁剪`、`budget self-check`、`上下文预算不足`、`model_ctx`、`history_ctx`）按 spec 原文。

## Review Focus

1. **摘要在一轮进行中完成**：`prepare_context` 读完锚点后后台任务推进了 `summary_upto_msg_id`，同一轮 `log_turn` 写完、下一轮再读——不得出现某轮既在梗概里又在层 2 里、或两边都没有。→ Task 7 `test_summary_lands_mid_turn_next_turn_consistent`。
2. **单轮超大**：层 1 只剩一轮（或当前未完成轮）就已超层 1 预算——不得死循环、不得把当前轮挪出层 1、不得把锚点挪到当前轮之后。→ Task 7 `test_single_oversized_turn_not_demoted`。
3. **建单 / 退款单按钮的回复**：只有一条 assistant、没有用户消息——要并入上一轮，锚点取到它的 id，不得成为孤儿轮或让 State 翻倍。→ Task 4 `test_ticket_reply_appends_once_with_db_id`、Task 5 `test_button_reply_joins_previous_turn`。
4. **订单卡片暂停被放弃 / 续跑**：放弃的暂停轮不写历史，新消息从 START 重跑 `prepare_context`；续跑不重跑 `prepare_context`、不重复触发摘要。→ Task 7 `test_resume_does_not_rerun_prepare_context`。
5. **摘要失败 / 进程重启**：边界不动，下一轮仍超预算就再触发；连续失败时层 2 副本由兜底裁剪封顶。→ Task 6 `test_failed_summary_keeps_boundary`、Task 7 `test_layer2_fallback_trim_when_summary_lags`。

---

## 文件结构

| 文件 | 职责 |
|---|---|
| `app/memory/tokens.py`（新） | 唯一 token 口径：`count_tokens(messages)`、`count_text_tokens(text)`、`configure(chars_per_token)` |
| `app/memory/budget.py`（新） | `Budget` 数据类、`compute_budget(settings)`、`self_check(budget, measured_system_tokens)` |
| `app/memory/layers.py`（新） | `Turn` 切分、归层、`render_layer2`、`plan_demotion`、`LayeredView` |
| `app/memory/summarizer.py`（新） | `Summarizer.schedule / _run / shutdown` |
| `app/memory/trimming.py` | 保留 `trim_history`，默认计数器改走 `tokens.count_tokens` |
| `app/prompts/summary.py`（新） | 摘要 prompt |
| `app/prompts/agent.py` | `materials_message(...)` 取代三条 SystemMessage；系统提示措辞 |
| `app/repositories/summaries.py`（新） | `SummaryRepository` |
| `app/repositories/messages.py` / `conversations.py` | 落库过滤与返回 id、锚点读写、会话列表 |
| `app/graph/context.py`（新） | `make_prepare_context(...)` 节点 + `history_ctx` 日志 |
| `app/graph/state.py` / `nodes.py` / `agent.py` / `builder.py` / `runner.py` | reducer、节点接线、拼装、`model_ctx` |
| `app/api/routes/conversations.py`（新） | 两个只读接口 |
| `app/web/index.html` | 会话侧栏 |
| `db/init/06_ch07_context.sql`、`db/init/07_ch07_layers.sql`（新） | DDL（附录 A 原文 + 幂等外壳） |
| `evals/run_token_calibration.py`、`evals/run_summary_eval.py`、`evals/summary_cases.jsonl`（新） | 评估 |
| `scripts/demo_ch07.ps1`、`scripts/payloads/ch07_*.json`（新） | 端到端演示 |

---

### Task 1: 配置与唯一 token 口径

**Files:**
- Create: `app/memory/tokens.py`
- Modify: `app/core/config.py`、`app/memory/trimming.py`、`app/graph/agent.py`（只换计数器 import）、`app/services/chat_service.py`（同）、`app/api/deps.py`、`evals/harness.py`（字段改名）、`app/schemas/chat.py`、`app/api/routes/chat.py`、`.env.example`
- Test: `tests/memory/test_tokens.py`、`tests/core/test_config.py`、`tests/api/test_chat.py`

**Interfaces:**
- Produces:
  - `Settings` 新字段（默认值见 spec §12）：`model_context_window=64000`、`max_output_tokens=2000`、`max_user_input_tokens=2000`、`max_agent_steps=5`（`AliasChoices("MAX_AGENT_STEPS","AGENT_MAX_STEPS")`）、`tool_result_max_tokens=1200`、`rerank_top_k=10`（`AliasChoices("RERANK_TOP_K","KB_RERANK_TOP_K")`）、`history_target_turns=20`、`system_prompt_tokens_est=1200`、`evidence_tokens_per_item=400`、`summary_inject_max_tokens=600`、`summary_inject_segments=3`、`safety_margin_tokens=950`、`token_chars_per_token: float=1.5`（Task 12 校准后改）、`layer2_reply_chars=60`、`layer2_tool_inline_tokens=80`、`summary_max_chars=200`、`summary_timeout_seconds=20`、`summary_model: str|None=None`、`agent_token_budget: int|None=None`。删除 `agent_max_steps`、`kb_rerank_top_k` 字段名（全仓库改用新名）。`history_token_budget` 保留为 `int|None=None`，非空时 `get_settings()` 打 WARNING `HISTORY_TOKEN_BUDGET 已废弃`。
  - `app.memory.tokens`：`configure(chars_per_token: float) -> None`；`count_tokens(messages: Sequence[BaseMessage]) -> int`；`count_text_tokens(text: str) -> int`。内部固定调 `count_tokens_approximately(..., chars_per_token=<当前值>)`。
  - `TokenCounter` 类型别名从 `app.memory.tokens` 导出（`trimming.py` 改为 re-export）。

- [ ] **Step 1: 查文档** Context7 查 pydantic-settings `AliasChoices` / `validation_alias` 在 `BaseSettings` 上读环境变量的写法。
- [ ] **Step 2: 写失败测试**
  - `test_count_text_tokens_uses_configured_divisor`：`configure(1.0)` 后 `count_text_tokens("你好世界")` == 4；`configure(4.0)` 后 == 1。
  - `test_count_tokens_matches_text_plus_overhead`：单条 `HumanMessage("你好世界")` 在 1.0 下 == `count_tokens_approximately([...], chars_per_token=1.0)`。
  - `test_no_direct_approximate_counter_in_app`：遍历 `app/**/*.py`，除 `app/memory/tokens.py` 外源码不含 `count_tokens_approximately`。
  - config：`test_new_names_and_legacy_aliases`（`AGENT_MAX_STEPS=7` → `max_agent_steps==7`；`MAX_AGENT_STEPS=3` 同理；`KB_RERANK_TOP_K` / `RERANK_TOP_K` 同理）；`test_demo_config_fields`（六个演示变量读进对应字段）；把现有列名测试里的旧名换成新名。
  - API：`test_chat_rejects_message_over_user_input_budget`——`MAX_USER_INPUT_TOKENS=10`、`TOKEN_CHARS_PER_TOKEN=1` 时 20 个汉字 → 422，`detail` 含 `message too long`。
- [ ] **Step 3: 运行确认失败** `uv run pytest tests/memory/test_tokens.py tests/core/test_config.py tests/api/test_chat.py -q` → FAIL（模块不存在 / 字段不存在）。
- [ ] **Step 4: 实现** 上述 Interfaces；lifespan 启动时 `tokens.configure(settings.token_chars_per_token)`；超长校验放 `resolve_conversation` 之前的路由依赖（422，不建会话）。`deps.py` / `evals/harness.py` 改新字段名。`.env.example` 加「第 7 章」段落（spec §12 全部变量 + 演示配置注释行）。
- [ ] **Step 5: 全量** `uv run pytest -q` → PASS。
- [ ] **Step 6: 提交** `feat(ch07): settings for context budget and single token counting entry`；追记 dev-notes。

### Task 2: 预算、启动自检与 `log/app.log`

**Files:**
- Create: `app/memory/budget.py`
- Modify: `app/main.py`（`configure_app_logging`、lifespan）、`app/services/chat_service.py` + `app/api/deps.py`（ch01 `ChatService` 预算改用 `Budget.history`）、`.gitignore`（`log/`）
- Test: `tests/memory/test_budget.py`、`tests/test_main.py`

**Interfaces:**
- Consumes: Task 1 `Settings`、`count_tokens`。
- Produces:
  ```python
  @dataclass(frozen=True)
  class Budget:
      fixed: int; turn_peak: int; available: int; steady: int
      history: int; layer1: int; layer2: int
  def compute_budget(settings: Settings) -> Budget
  def self_check(budget: Budget, settings: Settings, measured_system_tokens: int | None) -> None  # 只打日志
  def configure_app_logging(log_dir: Path = Path("log")) -> None
  ```
  公式见 spec §5.1（`layer1=int(history*0.7)`、`layer2=int(history*0.3)`、`history=max(0, min(steady, available))`）。

- [ ] **Step 1: 写失败测试**
  - `test_demo_budget`：演示配置 → `fixed==6750, turn_peak==5600, available==5650, history==5650, layer1==3954, layer2==1695`。
  - `test_default_budget`：默认 → `available==47250, history==47250, layer1==33075, layer2==14175`。
  - `test_steady_caps_history`：`HISTORY_TARGET_TURNS=1` 默认窗口 → `history==4000`。
  - `test_window_too_small_clamps_to_zero`：`MODEL_CONTEXT_WINDOW=10000` 演示其余 → `history==0`。
  - `test_self_check_errors_when_one_turn_does_not_fit`（caplog）：上一条的 budget → ERROR 含 `上下文预算不足`；`test_self_check_warns_on_estimate_drift`：measured=2000、est=1200 → WARNING；正常 → INFO 含 `budget self-check` 与三个数。
  - `test_app_log_file_written`（tmp_path）：`configure_app_logging(tmp_path)` 后 `logging.getLogger("app.x").info("hi")` 写进 `tmp_path/"app.log"`；重复调用不重复加 handler。
- [ ] **Step 2: 运行确认失败。**
- [ ] **Step 3: 实现。** 文件 handler：`RotatingFileHandler(maxBytes=10*1024*1024, backupCount=5, encoding="utf-8")`，挂在 `app` logger 上（`app.context` 继承）。lifespan：`compute_budget` 存 `app.state.budget`，实测系统提示 = `count_tokens([build_agent_prompt(...)])` + 工具 schema JSON 的 `count_text_tokens`，调 `self_check`。
- [ ] **Step 4: 全量 PASS。**
- [ ] **Step 5: 提交** `feat(ch07): context budget from model window, startup self-check, app.log`；追记 dev-notes。

### Task 3: 数据层——DDL、ORM、仓库

**Files:**
- Create: `db/init/06_ch07_context.sql`、`db/init/07_ch07_layers.sql`、`app/repositories/summaries.py`
- Modify: `app/db/models.py`、`app/repositories/messages.py`、`app/repositories/conversations.py`、`Makefile`（`db-migrate-ch07`、`ctx-reset`，加进 `.PHONY` 与 help）
- Test: `tests/repositories/test_messages.py`、`tests/repositories/test_conversations.py`、`tests/repositories/test_summaries.py`

**Interfaces:**
- Produces:
  - ORM：`Conversation.summary: str|None`、`summary_upto_msg_id: int|None`、`layer1_from_msg_id: int|None`；`ConversationSummary(id, conversation_id, seq, from_msg_id, upto_msg_id, content, created_at)`，`UniqueConstraint("conversation_id","seq", name="uk_conv_seq")`。
  - `MessageRepository.append_turn(conversation_id, messages, *, low_confidence=()) -> dict[int, int]`：只写 `HumanMessage` 和无 tool_calls 的 `AIMessage`，返回「入参下标 → db id」。
  - `MessageRepository.load_range(conversation_id, after_id: int, upto_id: int) -> list[tuple[int, str, str]]`（id, role, content；`after_id < id <= upto_id`，只含 user / 无 tool_calls 的 assistant，老数据里的 tool 行过滤掉）。
  - `MessageRepository.list_transcript(conversation_id) -> list[dict]`（`{id, role, content, created_at}`，同一过滤）。
  - `@dataclass Anchors(summary: str|None, summary_upto: int, layer1_from: int)`（NULL→0）；`ConversationRepository.get_anchors(conversation_id) -> Anchors`；`set_layer1_from(conversation_id, new_id: int) -> None`（条件更新：只增不减）；`list_for_user(user_id) -> list[dict]`（`{conversation_id, created_at, updated_at, preview, summarized}`，`updated_at` 倒序，preview = 首条用户消息前 40 字，`summarized = summary_upto_msg_id is not None`）。
  - `SummaryRepository.append_segment(conversation_id, *, from_msg_id, upto_msg_id, content, inject_segments: int, inject_max_tokens: int) -> int | None`：一个事务插段（`seq=max+1`）、条件更新 `summary_upto_msg_id`（`IS NULL OR < upto`）、重算 `summary` 投影（最近 `inject_segments` 段按 seq 拼接，超 `inject_max_tokens` 从最老段丢）；条件更新影响 0 行或 `IntegrityError` → 回滚返回 `None`；成功返回 seq。`recent(conversation_id, n) -> list[str]`。
  - 每次 `append_turn` / `append_segment` 都更新 `conversations.updated_at`（侧栏排序用）。

- [ ] **Step 1: 写失败测试**（SQLite fixture）
  - `test_append_turn_skips_tool_steps_and_returns_ids`：入参 `[Human, AI(tool_calls), Tool, AI("答")]` → 返回 `{0: a, 3: b}`、`a<b`，表里两行。
  - `test_load_range_bounds_and_filters_legacy_tool_rows`：手插一条 `role="tool"` 行，`load_range` 不返回它，开区间 / 闭区间正确。
  - `test_anchors_default_zero` / `test_set_layer1_from_never_moves_back`。
  - `test_list_for_user_orders_previews_and_marks`：两个会话、他人会话不出现、新的在前、preview 截 40 字、`summarized` 正确。
  - `test_append_segment_appends_and_projects_last_three`：追加 4 段 → seq 1..4，`summary` 只含 2..4 段，`summary_upto_msg_id` = 最后一段 upto。
  - `test_append_segment_rejects_stale_boundary`：已到 100 再追加 upto=90 → `None`、段数不变。
- [ ] **Step 2: 运行确认失败。**
- [ ] **Step 3: 实现。** SQL 文件：内容为附录 A 原文，每条 `ALTER ... ADD COLUMN` 按 `05_ch06_tickets.sql` 的 `information_schema` + `PREPARE` 外壳包住（`CREATE TABLE IF NOT EXISTS` 本身幂等）。`Makefile`：`db-migrate-ch07` 依次 apply 06、07；`ctx-reset` 删除 `data/checkpoints.sqlite*`（PowerShell / sh 都能跑的写法，参考现有 target）。
- [ ] **Step 4: 全量 PASS**（ch02–ch06 里断言 tool 行落库的旧测试按 §3.3 改断言，在提交说明里列出改了哪些）。
- [ ] **Step 5: 提交** `feat(ch07): summary anchors, segment table and transcript-only message persistence`；追记 dev-notes（含「真实 MySQL 上 `make db-migrate-ch07` 跑两次」留到 Task 13 前补）。

### Task 4: State 挂 `add_messages`，`log_turn` 盖 DB id

**Files:**
- Modify: `app/graph/state.py`、`app/graph/nodes.py`（`make_resolve_reference` 不再写回 `messages`；`make_log_turn`）、`app/graph/runner.py`（两处按钮回复）
- Test: `tests/graph/test_state.py`、`tests/graph/test_graph.py`、`tests/graph/test_runner_ticket.py`

**Interfaces:**
- Consumes: Task 3 `append_turn -> dict[int,int]`。
- Produces: `TurnState.messages: Annotated[list[AnyMessage], add_messages]`；`TurnState.context: dict | None`（`turn_input` 置 `None`）；`log_turn` 返回 `{"messages": [...本轮消息，落库者 id=str(db_id)...], "trace": ...}`；按钮回复 `aupdate_state(config, {"messages": [reply_with_db_id], ...}, as_node="log_turn")`。

- [ ] **Step 1: 查文档** Context7 查 `aupdate_state` 对带 reducer 的通道是否走 reducer（预期：是）。
- [ ] **Step 2: 写失败测试**
  - `test_three_turns_do_not_duplicate_history`：同一 thread 跑三轮（闲聊路径即可），最终 State `messages` 条数 = 各轮 `turn_messages` 之和；用户消息和最终答复的 `id` 是数字字符串，且等于 MySQL 行 id。
  - `test_ticket_reply_appends_once_with_db_id`：建单后 State 末条是回复、`id` 为其 DB id、总条数 +1。
  - `test_abandoned_picker_turn_leaves_no_history`（已有类似测试则扩断言）：暂停后新消息 → State 不含被放弃轮的用户消息。
- [ ] **Step 3: 运行确认失败。**
- [ ] **Step 4: 实现。** `log_turn` 用 `append_turn` 返回的映射对本轮消息 `model_copy(update={"id": str(db_id)})`。
- [ ] **Step 5: 全量 PASS。**
- [ ] **Step 6: 提交** `feat(ch07): add_messages reducer with MySQL ids on persisted messages`；追记 dev-notes。

### Task 5: 分层纯函数 `app/memory/layers.py`

**Files:**
- Create: `app/memory/layers.py`
- Test: `tests/memory/test_layers.py`

**Interfaces:**
- Consumes: `count_tokens`、`count_text_tokens`；Task 3 `Anchors`。
- Produces:
  ```python
  @dataclass(frozen=True)
  class Turn:
      key: int                    # 用户消息 db id
      last_id: int                # 本轮最后一条落库消息 db id
      messages: list[BaseMessage]
  def split_turns(messages: Sequence[BaseMessage]) -> list[Turn]
      # 以 HumanMessage 起一轮；之前无 HumanMessage 的消息（按钮回复）并入上一轮；last_id 取轮内最后一个数字 id
      # 用户消息 id 非数字 → raise LegacyThreadError（提示 make ctx-reset）
  def assign_layers(turns, anchors: Anchors) -> tuple[list[Turn], list[Turn]]  # (layer2, layer1)；key<=summary_upto 的丢弃
  def render_layer2(turns: list[Turn], *, reply_chars: int, tool_inline_tokens: int) -> list[BaseMessage]
  def plan_demotion(layer1: list[Turn], budget: int, *, keep_last: int = 1) -> int | None
      # 从最老整轮起挪，直到 count_tokens(剩余层1) <= budget；最后 keep_last 轮永不挪；无需挪返回 None，否则返回新 layer1_from（被挪最后一轮的 last_id）
  def layer2_overflow_trim(rendered: list[BaseMessage], cap: int) -> list[BaseMessage]   # trim_messages(strategy="last", start_on="human", allow_partial=False)
  ```
  层 2 一行标识格式：`[tool {name} → {ok|failed}, ~{n} tokens omitted]`（AIMessage，无 tool_calls）。

- [ ] **Step 1: 写失败测试**
  - `test_split_turns_groups_tool_steps`；`test_button_reply_joins_previous_turn`（末尾一条孤立 AI 回复并入上一轮、`last_id` 为其 id）；`test_split_turns_rejects_legacy_ids`。
  - `test_assign_layers_by_turn_key`：锚点 (summary_upto=4, layer1_from=8)，轮键 1/5/9 → 丢 1、层 2 = [5]、层 1 = [9]。
  - `test_render_layer2_rules`：用户原文不变；答复 61 字 → 前 60 字 + `…`，60 字 → 不加；小工具结果（≤80 token）连同调用原样；大工具结果整组换成一行标识；`test_render_layer2_is_deterministic`（两次输出 `==`）。
  - `test_plan_demotion_minimal_batch`：三轮各 100 token、预算 220 → 只挪最老一轮，返回其 `last_id`；预算 1000 → `None`。
  - `test_single_oversized_turn_not_demoted`（Review Focus 2）：层 1 只一轮且超预算 → `None`。
  - `test_overflow_trim_drops_oldest_whole_turns`。
- [ ] **Step 2: 运行确认失败。** **Step 3: 实现。** **Step 4: PASS。**
- [ ] **Step 5: 提交** `feat(ch07): turn splitting, layer assignment, layer-2 rendering and demotion planning`；追记 dev-notes。

### Task 6: 后台摘要 `Summarizer` 与摘要 Prompt

**Files:**
- Create: `app/memory/summarizer.py`、`app/prompts/summary.py`
- Modify: `app/main.py`（lifespan 关闭时 `await summarizer.shutdown()`）、`app/api/deps.py`（单例 `get_summarizer()`）
- Test: `tests/memory/test_summarizer.py`

**Interfaces:**
- Consumes: Task 3 `MessageRepository.load_range`、`ConversationRepository.get_anchors`、`SummaryRepository.append_segment/recent`。
- Produces:
  ```python
  SummarizeFn = Callable[[str, list[str]], Awaitable[str]]   # (本批对话文本, 旧梗概背景) -> 梗概
  def build_summarize_fn(model: BaseChatModel, timeout: float) -> SummarizeFn
  class Summarizer:
      def __init__(self, summarize: SummarizeFn, messages, conversations, summaries, *,
                   max_chars: int, inject_segments: int, inject_max_tokens: int) -> None
      def schedule(self, conversation_id: int, upto: int, layer1_from: int) -> bool   # 起了任务返回 True；不 await
      def running(self, conversation_id: int) -> bool
      async def shutdown(self) -> None
  ```
  日志（logger `app.memory.summarizer`）严格按 spec §7.1 的 start / skip(reason=running|covered|race|empty) / done 第N段 / failed(reason=...) 格式，带区间与 `latency_ms`，不含梗概原文以外的用户原文（done 行打 `chars=`，不打内容）。
  Prompt（§7.2）：系统部分写死规则（只提炼事实与诉求四类、不得编、去寒暄、几十到一两百字、中文、纯文本）；旧梗概放「Background (already summarized, do not repeat or rewrite)」小节。

- [ ] **Step 1: 写失败测试**（fake `SummarizeFn`，SQLite）
  - `test_schedule_returns_immediately`：fake 内 `await asyncio.sleep(0.2)`；`schedule` 调用耗时 < 50ms 且返回 True；等任务完成后段数 1、`summary_upto` = `layer1_from`。
  - `test_single_flight_skips_second_schedule`（caplog 含 `summary skip` `reason=running`）。
  - `test_covered_range_skipped`。
  - `test_failed_summary_keeps_boundary`（Review Focus 5）：fake 抛异常 → `summary failed`、锚点与段数不变；再 schedule 一次成功。
  - `test_too_long_summary_rejected`：返回 201 字 → `failed reason=too_long`、不落库。
  - `test_old_segments_passed_as_background_only`：第二次摘要时 fake 收到的 background == 第一段内容，送进来的对话文本不含第一段区间的消息。
  - `test_shutdown_cancels_running_tasks`。
- [ ] **Step 2: 运行确认失败。** **Step 3: 实现**（任务句柄存 `self._tasks: dict[int, asyncio.Task]`，`add_done_callback` 移除）。**Step 4: PASS。**
- [ ] **Step 5: 提交** `feat(ch07): background append-only conversation summarizer`；追记 dev-notes。

### Task 7: `prepare_context` 节点、消解 / 意图历史、`history_ctx`

**Files:**
- Create: `app/graph/context.py`
- Modify: `app/graph/builder.py`（`START → prepare_context → resolve_reference`；`GraphDeps` 加 `conversations`、`summarizer`、`budget`、`layer2_reply_chars`、`layer2_tool_inline_tokens`）、`app/graph/nodes.py`（`resolve_reference` / `classify_intent` 用 `context`）、`app/graph/resolve.py`（`format_history(window, summary=None)`）、`app/api/deps.py`
- Test: `tests/graph/test_context.py`、`tests/graph/test_resolve.py`

**Interfaces:**
- Consumes: Tasks 3、5、6。
- Produces: `make_prepare_context(conversations, summarizer, budget: Budget, *, reply_chars, tool_inline_tokens) -> Node`，写 `state["context"] = {"summary": str|None, "layer2": list[BaseMessage], "layer1": list[BaseMessage], "layer2_tokens": int, "layer1_tokens": int, "summary_upto": int, "layer1_from": int}`。流程按 spec §6.2 1–6 步；兜底裁剪按 spec §14（`> 2*layer2` → `layer2_overflow_trim(..., 2*layer2)`）。`history_ctx` 写 logger `app.context`，格式 spec §9。`resolve_reference` 的 `window` 取 `context` 里层 2 渲染 + 层 1 的最近 `history_turns` 轮（`history_window` 现有逻辑作用在这份列表上），`format_history` 首行加 `Earlier summary: …`（有梗概时）。

- [ ] **Step 1: 写失败测试**（fake summarizer 记录 `schedule` 调用；`Budget` 手工构造小预算）
  - `test_no_demotion_no_summary_when_within_budget`（验收 3 单测版）：大预算、10 轮 → 锚点不动、未 schedule、日志无 `层1 降级`。
  - `test_demotes_oldest_turns_and_persists_anchor`：日志含 `层1 降级 0→{id}`，`conversations.layer1_from_msg_id` 已更新，`context["layer1"]` 不含被挪轮。
  - `test_triggers_summary_without_waiting`：层 2 超预算 → `schedule(conv, summary_upto, layer1_from)` 被调一次；日志含 `summary trigger 层2 约` 与 `> 预算`；本轮 `context["layer2"]` 仍含该批。
  - `test_layer2_fallback_trim_when_summary_lags`（Review Focus 5）。
  - `test_history_ctx_logged_every_turn_including_chitchat`：闲聊路径跑一轮，`app.context` 有 `history_ctx` 记录、含用户原文。
  - `test_summary_lands_mid_turn_next_turn_consistent`（Review Focus 1）：第一轮 `prepare_context` 之后手动 `append_segment` 推进边界，第二轮 `context` 中层 2 不含已摘要轮，所有轮恰好落在三处之一。
  - `test_resume_does_not_rerun_prepare_context`（Review Focus 4）：订单卡片暂停 → 续跑，`trace` 里 `prepare_context` 只出现一次，schedule 次数不变。
  - resolve：`test_format_history_prepends_summary_line`；`test_resolver_sees_order_id_from_summary`（fake resolver 断言收到的历史文本含梗概里的订单号）。
- [ ] **Step 2: 运行确认失败。** **Step 3: 实现。** **Step 4: 全量 PASS。**
- [ ] **Step 5: 提交** `feat(ch07): prepare_context node with demotion, summary trigger and history_ctx`；追记 dev-notes。

### Task 8: 主力 Agent 拼装、`model_ctx`、硬约束

**Files:**
- Modify: `app/graph/agent.py`、`app/prompts/agent.py`、`app/api/deps.py`
- Test: `tests/graph/test_agent.py`、`tests/prompts/test_agent_prompt.py`（无则新建）

**Interfaces:**
- Consumes: Task 7 `state["context"]`。
- Produces:
  - `materials_message(*, summary: str|None, resolved: str|None, refund: str|None, evidence: str|None) -> HumanMessage | None`：小节顺序 `Earlier conversation summary` → `Standardized question` → `Refund decision` → `Knowledge evidence`，全空返回 `None`。`refund_text(order, picked) -> str`、`evidence_text(standard_question, citations) -> str` 取代原 `refund_message` / `evidence_message` / `standardized_message`（删掉这三个）。
  - 系统提示 rule 9 与 refund 文案里「Knowledge evidence system message」→「the Knowledge evidence section of the materials message after the customer's question」。
  - `build_agent_graph(..., max_steps, token_budget: int, max_output_tokens: int, tool_result_max_tokens: int, layer1_budget: int)`：去掉 `history_token_budget` / `token_counter` 参数；模型 `bind_tools` 前 `.bind(max_tokens=max_output_tokens)`（Context7 先查 `ChatOpenAI` 的 `max_tokens` 绑定方式）；`deps.py` 传 `token_budget = settings.agent_token_budget or settings.max_agent_steps * settings.model_context_window`。
  - 拼装：`[system, *layer2, *trim_messages(neutralize_history(layer1), strategy="last", start_on="human", max_tokens=layer1_budget, token_counter=count_tokens), turn_messages[0], materials?, *turn_messages[1:]]`。
  - 工具结果截断：`agent_tools` 里结果 `count_text_tokens(content) > tool_result_max_tokens` → content 换成 `json.dumps({"ok": <原 ok>, "truncated": True, "partial": <按比例截短的原文>})`。
  - `model_ctx` 日志（`app.context`，每次调模型前）：格式 spec §9。

- [ ] **Step 1: 写失败测试**（`ToolScriptedChatModel` 记录收到的消息）
  - `test_exactly_one_system_message_and_order`：带梗概 + 证据 + 标准问法的一轮 → 收到的序列类型依次为 System、层 2…、层 1…、Human(当前句)、Human(材料)；材料文本含四小节且顺序正确；System 文本不含梗概 / 证据内容。
  - `test_prefix_stable_across_two_calls`：同一 State 拼两次，system + 层 2 部分 `==`。
  - `test_no_materials_message_when_nothing_to_add`。
  - `test_tool_result_truncated_to_budget`：工具返回超长 → ToolMessage 内容 JSON 含 `"truncated": true`。
  - `test_model_ctx_logged_per_step`：两步 ReAct → 两条 `model_ctx`，含 `step=1` / `step=2`、`window_msgs=`、`tokens≈`。
  - `test_token_budget_default_derived`（deps 层）：未配 `AGENT_TOKEN_BUDGET` → `max_agent_steps * model_context_window`。
  - 现有 ch05/ch06 agent 测试里断言 SystemMessage 证据的，改为断言材料消息。
- [ ] **Step 2: 运行确认失败。** **Step 3: 实现。** **Step 4: 全量 PASS。**
- [ ] **Step 5: 提交** `feat(ch07): layered agent context, single system message, materials after the user turn`；追记 dev-notes。

### Task 9: 会话只读接口

**Files:**
- Create: `app/api/routes/conversations.py`
- Modify: `app/api/routes/__init__.py` / `app/main.py`（挂路由）
- Test: `tests/api/test_conversations.py`

**Interfaces:**
- Consumes: Task 3 `list_for_user`、`list_transcript`、`get_owned`。
- Produces: `GET /api/conversations?user_id=` → `list[ConversationItem]`；`GET /api/conversations/{id}/messages?user_id=` → `list[TranscriptMessage]`（`app/schemas/chat.py` 加这两个模型）；归属不符 / 不存在 404；数据库不可用 503（同 `resolve_conversation` 的处理）。

- [ ] **Step 1: 写失败测试**：`test_list_only_own_newest_first`、`test_list_preview_and_summarized_flag`、`test_messages_returns_transcript_only`（含老数据 tool 行与带 tool_calls 的 assistant 行时被过滤）、`test_messages_of_other_user_404`、`test_missing_user_id_422`。
- [ ] **Step 2: 运行确认失败。** **Step 3: 实现。** **Step 4: PASS。**
- [ ] **Step 5: 提交** `feat(ch07): read-only conversation list and transcript endpoints`；追记 dev-notes。

### Task 10: 前端会话侧栏（Vibe Coding，浏览器验证）

**Files:**
- Modify: `app/web/index.html`

按 spec §11：左侧栏（≥768px 常驻，窄屏抽屉）、项 = 预览 + 相对时间 + 「Summarized」小标、当前会话高亮；点击切换 → `GET …/messages` 回载、`conversationId` 切换；流式进行中禁止切换；「New chat」只开新会话并刷新侧栏；每轮 `done` 后刷新侧栏；侧栏请求失败静默隐藏列表；回载历史不恢复旧按钮 / 卡片。

- [ ] **Step 1: 实现。**
- [ ] **Step 2: 浏览器验证**（`.claude/launch.json` 起 dev server，`preview_start`）：开两个会话各聊一轮 → 侧栏两项、新在前；切回第一个 → 历史回载、继续发消息成功；断开后端时侧栏隐藏、页面不报错；375px 宽度抽屉可用。截图存 `dev-notes/ch07-assets/`。
- [ ] **Step 3: 提交** `feat(ch07): conversation sidebar with transcript reload`；追记 dev-notes。

### Task 11: 摘要 Prompt 评估（替代 TDD）

**Files:**
- Create: `evals/summary_cases.jsonl`、`evals/run_summary_eval.py`
- Modify: `Makefile`（`eval-summary`）

- [ ] **Step 1: 写评估集** ≥ 12 条，每条 `{id, background: [..], dialogue: [[role, text], ...], must_keep: [..], kind}`，kind 覆盖：订单号、手机号、商品型号、多诉求、未解决问题、纯寒暄、带旧梗概背景、中英混合。
- [ ] **Step 2: 写评估脚本**：用 `build_summarize_fn` 真跑上游；指标：`must_keep` 召回率（≥ 90%）、编造率（输出中正则 `\d{4,12}` 及评估集标注的型号不在 dialogue+background → 0 容忍）、长度合规（≤ `SUMMARY_MAX_CHARS` 且短于原文，100%）、寒暄类输出 ≤ 30 字。报告写 `evals/reports/summary-<date>.md`。
- [ ] **Step 3: 跑** `make eval-summary` → 达标；不达标改 `app/prompts/summary.py` 后重跑，每轮结果记 dev-notes（防评估集泄漏：prompt 不得出现评估集原文，加 `test_summary_prompt_has_no_eval_text` 守卫）。
- [ ] **Step 4: 提交** `eval(ch07): summary prompt eval set and runner`；追记 dev-notes。

### Task 12: token 口径校准 + 回归评估

**Files:**
- Create: `evals/run_token_calibration.py`
- Modify: `app/core/config.py`（`token_chars_per_token` 默认值）、`.env.example`、`Makefile`（`eval-tokens`）

- [ ] **Step 1: 写校准脚本**：构造 ≥ 20 份真实形态上下文（中文用户句 + 英文答复 + 工具 JSON + 证据，取自 `evals/dialogue_cases.jsonl`、ch06 演示输出），逐份调上游拿 `usage_metadata["input_tokens"]`，对比字符数拟合 `chars_per_token`（最小二乘过原点），报告每类内容的单独比值，并复核 `EVIDENCE_TOKENS_PER_ITEM=400`、`SYSTEM_PROMPT_TOKENS_EST=1200` 在校准值下是否仍成立（偏差 > 20% 在报告里标出并给建议值）。
- [ ] **Step 2: 跑** `make eval-tokens`，按报告改默认 `TOKEN_CHARS_PER_TOKEN`（以及必要时的两个估计值）——同一提交；全量测试 PASS（Task 2 的预算测试不依赖除数，应不受影响）。
- [ ] **Step 3: 回归**：重跑 `make eval-intent eval-resolve eval-dialogue eval-rag`（受拼装与消解历史改动影响），与 ch06 报告对比不退化；退化则定位到 Task 7/8 修，记 dev-notes。
- [ ] **Step 4: 提交** `eval(ch07): calibrate token divisor and rerun regression evals`；追记 dev-notes。

### Task 13: 端到端演示

**Files:**
- Create: `scripts/demo_ch07.ps1`、`scripts/payloads/ch07_*.json`、`dev-notes/ch07-demo-output.txt`
- Modify: `Makefile`（`demo-ch07`）、`README.md`（ch07 段：`make db-migrate-ch07`、`make ctx-reset`、演示配置）

- [ ] **Step 1: 迁移** 真实 MySQL 上 `make db-migrate-ch07` 跑两次（第二次无报错），`make ctx-reset`。
- [ ] **Step 2: 演示脚本**：
  - 段 1（默认配置）：同一会话 22 轮（物流 / 订单 / 商品 / 退款混合，含工具调用）→ 断言日志无 `层1 降级` / `summary trigger`、无 error 事件（验收 1、3）。
  - 段 2（演示配置重启）：启动日志含 `budget self-check` 与 `5650` / `3954` / `1695`；第 1 轮报订单号与诉求，继续聊到出现 `层1 降级`、`summary trigger`、`summary done 第1段`；再问「最开始那个订单后来怎么说」→ 答复含该订单号与诉求关键词（验收 2）；取该轮 `turn ... latency_ms` 行与 `summary done` 行时间戳证明摘要完成晚于触发轮回复结束（验收 4）。
  - 段 3：`Select-String model_ctx`、`history_ctx` 各摘一段进输出。
- [ ] **Step 3: 跑** `make demo-ch07`，输出存 `dev-notes/ch07-demo-output.txt`；浏览器复验验收 5（Task 10 截图可复用，补一张切回旧会话后继续聊的截图）。
- [ ] **Step 4: 提交** `docs(ch07): end-to-end demo script and output`；追记 dev-notes。
