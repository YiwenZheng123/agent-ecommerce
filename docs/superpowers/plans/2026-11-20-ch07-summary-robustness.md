# ch07 摘要层稳健性（M1 / M3）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 摘要批次有 token 上限、失败按指数退避；投影永远保留第 1 段，中间省略时加标记。

**Architecture:** 批次切分与退避都在 `Summarizer`（内存状态，一进程一个）；投影规则在 `SummaryRepository._project`；两份提示词各补一句解释标记。

**Tech Stack:** Python、asyncio、SQLAlchemy async、pytest（`session_factory` fixture 用 SQLite）。

**Spec:** `docs/superpowers/specs/2026-11-20-ch07-summary-robustness-design.md`

## Global Constraints

- `SUMMARY_MAX_CHARS=800`、压缩 3 轮 / 目标 60%、`SYSTEM_PROMPT_TOKENS_EST=2500`、`EVIDENCE_TOKENS_PER_ITEM=250`、除数 3.0 不动
- 日志只记数字，不记用户文本
- 标记文字：`SUMMARY_GAP_MARKER = "（中间部分梗概已省略）"`
- 退避：跳过次数 `min(2**(n-1), 8)`

## Review Focus

- 区间开头不是 user 行（例如 ctx-reset 后的旧行）→ 归入第一轮，不丢、不报错
- 单轮就超过上限 → 仍摘这 1 轮（否则永远卡住）
- 被截断的段写入后锚点前移到截断处，下一次 `schedule` 从截断处继续，不重叠（复用现有 fresh 锚点逻辑）
- 只有 1 段 / 2 段时投影不加标记
- 退避期间 `running` 拦截与 backoff 拦截互不吞掉计数（running 时不减跳过次数）

---

### Task 1: 批次 token 上限（M1-a）

**Files:** Modify `app/memory/summarizer.py`、`app/api/deps.py`、`tests/memory/test_summarizer.py`、`tests/graph/test_context.py:333`

**Interfaces:** `Summarizer(..., batch_max_tokens: int, compress=None)`（必填关键字）；模块函数 `cap_batch(rows: list[tuple[int,str,str]], max_tokens: int) -> tuple[list[tuple[int,str,str]], bool]`，返回（切出的行，是否截断）。

- [ ] 测试：`test_batch_capped_to_oldest_whole_turns`（上限放得下 2 轮 → 段 `upto_msg_id == ids[3]`，锚点 = `ids[3]`，送给模型的对话含 1000/1001、不含 1002）；`test_single_turn_over_cap_still_summarized`（上限 1 → 摘 1 轮，`upto == ids[1]`）；`test_batch_under_cap_uses_layer1_from`（上限很大 → `upto == layer1_from`）；`test_capped_batch_continues_from_cut`（第二次 schedule 从 `ids[3]` 之后开始）；`cap_batch` 区间开头非 user 行归入第一轮
- [ ] 跑测试看红
- [ ] 实现 `cap_batch` 与 `_run` 中的使用；`summary start` 日志加 `capped=0/1`；deps 传 `compute_budget(settings).layer2`
- [ ] 跑 `uv run pytest tests/memory tests/graph -q` 全绿；提交

### Task 2: 失败退避（M1-b）

**Files:** Modify `app/memory/summarizer.py`、`tests/memory/test_summarizer.py`

**Interfaces:** `Summarizer.backoff_remaining(conversation_id) -> int`（测试与日志用）。

- [ ] 测试：`test_failure_backs_off_exponentially`（连续失败：跳过 1 → 2 → 4 次触发，每次跳过打 `reason=backoff`，`schedule` 返回 False）；`test_backoff_capped_at_eight`；`test_success_resets_backoff`；`test_exception_counts_as_failure`；`test_running_does_not_consume_backoff`
- [ ] 跑测试看红
- [ ] 实现：`_failures`、`_skip` 两个 dict；`_run` 在 summary_ok 失败 / 异常时 `_record_failure`，写入成功时 `_record_success`
- [ ] 跑测试全绿；提交

### Task 3: 投影保留第 1 段 + 提示词（M3）

**Files:** Modify `app/repositories/summaries.py`、`app/prompts/resolve.py`、`app/prompts/agent.py`、`tests/repositories/test_summaries.py`、`tests/prompts/test_agent_prompt.py`、resolve 提示词测试

**Interfaces:** `_project(first: str | None, recent: list[str], max_tokens: int, *, gap: bool) -> str` 由 repo 内部决定；`SUMMARY_GAP_MARKER` 从 `app.repositories.summaries` 导出。

- [ ] 测试：`test_projection_keeps_first_segment_with_gap_marker`（4 段、上限只容 2 段 → `seg1\n（中间部分梗概已省略）\nseg4`）；`test_projection_contiguous_has_no_marker`（3 段全放得下 → 无标记）；`inject_segments=3` 且 5 段、上限很大 → `seg1 + 标记 + seg3..seg5`；改写现有两条投影测试；提示词测试断言含标记文字
- [ ] 跑测试看红
- [ ] 实现投影：按 seq 读第 1 段 + 最新 n 段；从第 1 段之后最旧的开始丢，第 1 段和最新段永远保留；seq 不连续时插标记
- [ ] 两份提示词补一句
- [ ] 跑全量 `uv run pytest -q`；提交

### Task 4: 验收与记录

- [ ] `uv run pytest -q` 全绿
- [ ] `make eval-summary` 通过
- [ ] `make ctx-reset && make demo-ch07` 全部检查 PASS
- [ ] 每阶段在 `dev-notes/ch07.md` 追加记录；提交
