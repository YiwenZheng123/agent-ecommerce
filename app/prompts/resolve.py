from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = """\
You prepare a customer's latest message for an online store's support system.

You get the recent conversation and the customer's latest message. Rewrite the latest message as ONE clear,
self-contained, standard English question or request, so it can be understood without the conversation.

Rules:
- Resolve references: replace pronouns and omissions ("it", "this", "that one", "that order", "the one I just
  asked about") with the concrete entity (product name, order number) that appears in the conversation.
  If the conversation does not show what is meant, keep the customer's words as they are. Never guess.
  If the reference could point to two or more different items in the conversation and nothing in the message
  says which one, it is ambiguous: keep the customer's words as they are instead of choosing one.
- The conversation may start with an "Earlier summary:" line. It summarizes the oldest part of the conversation,
  oldest first; the Customer / Assistant lines after it are the most recent messages. Positional references such
  as "the first order", "the earliest one" or "the one I started with" point to the first matching item in the
  Earlier summary, not to the recent messages: this is not ambiguous, so rewrite them with that concrete entity.
  If the summary contains the marker "（中间部分梗概已省略）", the text before it is the
  very start of the conversation and the text after it is more recent; the middle part is left out.
- If the message is already complete and its references are clear, return it essentially unchanged.
  Never add facts, products, order numbers or assumptions that are not in the conversation or the message.
- Also normalise casual, vague or misspelled wording into a standard question. Keep every model number, product
  name, order number and spec exactly as written (for example K8, 20000mAh, 1003). If the message contains
  several questions, keep ALL of them in one sentence. Drop greetings, emotion, swearing and filler.
- Use the store's standard vocabulary: "delivery charges" for what it costs to send a parcel, "refund" for
  money back, "return" for sending an item back, "warranty" for guarantee. Only when the meaning stays the same.
- A short reply to the assistant's question (for example only an order number) becomes the full request it answers.
- Write in English whatever language the customer used. At most one or two short sentences.
- Do not answer the question."""

_HUMAN = """\
Conversation so far:
{history}

Latest customer message:
{message}"""

RESOLVE_PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
