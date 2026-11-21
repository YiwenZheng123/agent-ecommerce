# ch07 摘要层稳健性修复（M1 / M3）设计

日期：2026-11-20　分支：`fix/ch07-summary-robustness`　来源：`dev-notes/ch07.md` 整条分支终审的 M1、M3

## 意图

ch07 的第 3 层（异步摘要段）有两个稳健性问题，终审时留给用户决定：

- **M1**：摘要失败后没有任何退避。层 2 每次超预算都会重新触发，而且批次 `(summary_upto, layer1_from]` 随层 1 降级越积越大，越大越容易 `too_long`；一直失败时每轮最多 4 次 LLM 调用（1 次初稿 + 3 轮压缩）。与此同时，层 2 兜底裁剪会丢掉最旧的轮次，这些事实既不在梗概里，也不在层 2 里。
- **M3**：投影只放得下约 2 段（`SUMMARY_MAX_CHARS=800` ≈ 267 token，上限 600 token），第 1 段被挤掉以后，指代改写和 agent 提示词仍把「梗概的第一项」当作对话开头，「最开始那个订单」会解析错。

## 目标 / 非目标 / 反目标

- 目标：失败时控住 LLM 调用成本；批次大小有上界，层 2 能逐段追上；第 1 段永远在投影里，「最开始」一直指对。
- 非目标：持久化退避状态（重启清零即可）；改摘要 / 压缩提示词；改预算公式。
- 反目标：用户这一轮等待摘要；同一条消息被摘进两段；投影超出 `SUMMARY_INJECT_MAX_TOKENS` 却不说明原因。

## 约束

技术栈不变；`SUMMARY_MAX_CHARS=800`、压缩循环（3 轮、目标 60%）、`SYSTEM_PROMPT_TOKENS_EST=2500`、`EVIDENCE_TOKENS_PER_ITEM=250`、除数 3.0 不动；TDD。

## 方案

**M1**（用户选 C）

- A. 只限批次大小：失败概率下降，但一直失败时每轮仍可能 4 次调用。
- B. 只做退避：成本受控，但批次照样越积越大，恢复后更容易失败。
- **C. 两个都做（选中）**：A 解决「为什么失败」，B 解决「失败时别烧钱」。上限按 token 算（用户选择）。

**M3**（用户选 B）

- A. 投影前加省略标记并软化提示词：第 1 段丢了以后「最开始」永远答不了。
- **B. 第 1 段永远保留（选中）**：投影 = 第 1 段 + 放得下的最新段，中间有省略时插标记。
- C. 调大 `SUMMARY_INJECT_MAX_TOKENS`：只推迟问题，并挤占层 1 / 层 2，不采用。

## 设计

### M1-a 批次上限（`app/memory/summarizer.py`）

- `Summarizer` 新增必填关键字参数 `batch_max_tokens`；`app/api/deps.py` 传 `compute_budget(settings).layer2`（演示 1530，默认 14235）。
- `_run` 在 `load_range` 之后按整轮切批：以 `user` 行开一轮（区间开头若有非 user 行，归入第一轮），逐轮累加对话文本（与送给模型的「用户：…/客服：…」行相同）的 `count_text_tokens`，不超过上限就继续；**至少 1 轮**。
- 全部轮次都放得下：段的 `upto_msg_id` 仍是 `layer1_from`（行为不变）。被截断：`upto_msg_id` = 最后一轮最后一行的 id。下一轮的 user 消息 id 一定更大，所以 `assign_layers`（`key <= summary_upto`）按整轮切分，不会切到半轮。
- 剩下的轮次仍留在层 2；层 2 下一轮仍超预算就会触发下一段，一轮追一段。
- `summary start` 日志另记实际区间和是否截断（`capped=1`），只记数字。

### M1-b 退避（`app/memory/summarizer.py`）

- 内存中按会话记：连续失败次数 `n`，以及剩余要跳过的触发次数。
- 失败（`too_long`、`empty`、任何异常，含超时）：`n += 1`，跳过次数 = `min(2**(n-1), 8)`，即 1、2、4、8、8…
- 成功写入一段：两者清零。`covered` / `race` / 空区间这类跳过不算成功，也不算失败，计数不变。
- `schedule()` 发现跳过次数 > 0：减 1，打 `summary skip conversation=… reason=backoff remaining=…`，返回 False。
- 重启清零（Summarizer 每进程一个）。

### M3 投影保留第 1 段（`app/repositories/summaries.py` + 两份提示词）

- `_project(first, recent, max_tokens)`：`recent` 是最新 `inject_segments` 段（最旧在前），`first` 是 seq 最小的那段。
  - 候选 = 第 1 段 + `recent` 中除第 1 段外的各段。从第 1 段之后最旧的一段开始丢，直到放得下；**第 1 段和最新段永远保留**。
  - 第 1 段和留下的第一段之间有段被丢（seq 不连续）时，在两者之间插一行 `SUMMARY_GAP_MARKER = "（中间部分梗概已省略）"`。
- 第 1 段 + 最新段本身就超上限时照样两段都保留（与「最新段永远保留」的现有约定同理）；按当前配置 2 × 267 + 标记 ≈ 540 < 600，不会发生。（builder 的决定）
- `append_segment` 多读一次 seq 最小的段，传给 `_project`。`recent()`（摘要背景）不变。
- 提示词：
  - `app/prompts/resolve.py`：在「Earlier summary」那条后补一句：若梗概里有「（中间部分梗概已省略）」这一行，标记前是对话最开头，标记后是较近的部分，中间有省略；位置类指代仍指向梗概的第一项。
  - `app/prompts/agent.py` 第 10 条：同样补一句。系统提示约多 40 token，估计值 2500 不变（实测约 2883 → 约 2920，偏差约 17%，仍在 20% 以内；启动自检会验证）。

## 测试（TDD）

- `tests/memory/test_summarizer.py`：批次超上限时只摘最早的整轮，`upto` = 最后一轮最后一行；单轮超上限仍摘 1 轮；全部放得下时 `upto=layer1_from`；失败后依次跳过 1 / 2 / 4 次触发，且跳过次数封顶 8；成功后清零；异常也计失败。
- `tests/repositories/test_summaries.py`：4 段时投影 = 第 1 段 + 标记 + 最新段（按 token 上限）；段连续时没有标记；改写现有的 `test_append_segment_appends_and_projects_last_three` / `test_projection_drops_oldest_segments_over_token_cap`，使其符合新规则。
- `tests/prompts/`：两份提示词含标记文字。
- 收尾：`uv run pytest -q`、`make eval-summary`、`make ctx-reset && make demo-ch07`。

## 留给 builder

批次切分和投影函数的具体拆分方式；日志措辞（只记数字，不记用户文本）。
