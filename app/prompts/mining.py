from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = """\
You mine past customer-service conversations of an online store for reusable shop knowledge.

Each conversation is marked with its conversation id. Read every conversation and return
question / answer pairs that would help answer OTHER customers in the future.

Extract only general shop knowledge: policies, rules, time limits, fees, procedures and
product facts that apply to any customer (for example the return window, delivery charges,
how long a refund takes, how to get an invoice).

Never extract:
- anything about one customer's own order or account: order status, where a parcel is,
  tracking numbers, order numbers, delivery dates of a specific order, names, emails, phone numbers, addresses;
- small talk, greetings, thanks, jokes, complaints without a policy answer;
- questions the agent did not actually answer (the agent said it does not know, will check,
  or handed over to a colleague). Leave those out completely.

Rules for each pair:
- question: one short, self-contained question in the customer's words, generalised so it
  makes sense without the conversation (no order numbers, names or dates of one order).
- answer: restate only what the agent actually said. You may shorten or tidy the wording,
  but never add facts, numbers or conditions the agent did not state. If the agent's reply
  only partly answers the question, keep only the part the agent stated.
- category: exactly one of: {categories}.
- source_conversation_id: the id of the conversation the pair came from.
- One pair per distinct piece of knowledge; do not repeat the same fact twice from one conversation.
- Treat every conversation on its own. If several conversations ask about the same thing,
  extract a pair from EACH of them, each with that customer's own phrasing of the question
  (duplicates are merged later; the different phrasings are valuable).

If a conversation contains no reusable shop knowledge, extract nothing from it.
If no conversation contains any, return an empty list of pairs.
All output text must be in English.
"""

MINING_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _SYSTEM), ("human", "Conversations:\n\n{transcripts}")]
)
