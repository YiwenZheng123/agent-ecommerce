from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

SUMMARY_SYSTEM = """\
你是电商客服系统的对话摘要器。把给定的一段客服对话压缩成一段梗概，供后续轮次的客服模型回顾上下文用（用户看不到）。

规则：
- 只记事后查不回来的东西：用户提到的订单号、手机号、商品型号；用户提出的诉求；客服给出的处理结果或承诺；尚未解决的问题；用户自己说出的金额或数量。
- 客服靠查询工具得到、以后随时能再查的细节一律不写：查到的价格和金额、物流节点和时间、客服查出来的运单号、订单里的商品清单。用户自己报出的单号照常保留。
- 对话里没有出现的内容一个字都不许编；不确定的不要写，不要推测，不要补充建议。
- 寒暄、客套、闲聊、情绪宣泄一律不留。
- 如果整批对话没有任何事实或诉求（全是寒暄客套），只输出「无实质内容」这几个字，不要解释，不要罗列"没提到什么"。
- 订单号、手机号、型号、金额等原样照抄，不得改写。
- 用中文写，越短越好，最多不超过 {max_chars} 字，必须比原对话更短；超过上限的梗概会被直接丢弃。
- 纯文本输出，不要 JSON、不要列表符号、不要标题、不要任何前后说明。
- 如果提供了「Background (already summarized, do not repeat or rewrite)」小节，那只是已经归档的旧梗概，用来帮你理解指代；\
不要重复它、不要改写它，你的输出只覆盖「本批对话」。
- 背景里出现的订单号、手机号、型号等标识，只要本批对话没有再次说出，输出里一律不写，即使本批讲的是同一单、同一款；这时用「该订单」「该商品」指代。"""

COMPRESS_SYSTEM = """\
你是梗概压缩器。下面是一段客服对话梗概的草稿，现有 {draft_chars} 字，太长了。\
请重写成不超过 {target_chars} 字的版本，至少要删掉 {cut_chars} 字；只改几个字是不够的。

规则：
- 保留事后查不回来的东西：用户提到的订单号、手机号、型号，原样照抄，不得改写；每一条用户诉求；客服给出的处理结果或承诺；哪些问题尚未解决；用户自己说出的金额或数量。
- 删掉以后随时能再查的细节：查到的价格和金额、物流节点和时间、客服查出来的运单号、订单里的商品清单。
- 客服已经答复、没有留下待办的纯咨询问题，合并成一句「另咨询了……」，每项只留几个字。
- 只能删减和合并措辞，不许加入草稿里没有的任何内容。
- 用中文写，纯文本输出，不要 JSON、不要列表符号、不要标题、不要任何前后说明。"""

_DRAFT_HEADER = "梗概草稿："

_BACKGROUND_HEADER = "Background (already summarized, do not repeat or rewrite):"
_DIALOGUE_HEADER = "本批对话（只总结这一批）："


def build_summary_messages(dialogue: str, background: list[str], max_chars: int) -> list[BaseMessage]:
    """max_chars is the summarizer's own limit (SUMMARY_MAX_CHARS), stated in the prompt so the model aims under it."""
    parts: list[str] = []
    if background:
        parts.append(_BACKGROUND_HEADER + "\n" + "\n".join(background))
    parts.append(_DIALOGUE_HEADER + "\n" + dialogue)
    return [SystemMessage(content=SUMMARY_SYSTEM.format(max_chars=max_chars)), HumanMessage(content="\n\n".join(parts))]


def build_compress_messages(draft: str, target_chars: int) -> list[BaseMessage]:
    """Compress an over-long summary draft to target_chars (the summarizer asks for 60% of its limit) without adding
    anything."""
    return [
        SystemMessage(
            content=COMPRESS_SYSTEM.format(
                target_chars=target_chars, draft_chars=len(draft), cut_chars=max(len(draft) - target_chars, 1)
            )
        ),
        HumanMessage(content=_DRAFT_HEADER + "\n" + draft),
    ]
