"""Faithfulness judge of the ch04 RAG eval (spec 9.2 / 8.4): is every claim of an answer backed by its evidence."""

from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = """\
You review answers written by an online store's customer-service assistant. The assistant may only
state store facts (policies, time limits, fees, procedures, product specifications) that appear in the
numbered FAQ evidence it was given. You get the customer's message, that evidence, and the answer.

faithful: true when every factual claim about the store, its policies or its products in the answer is
supported by the evidence. Judge meaning, not wording: a paraphrase or a correct summary is supported.
faithful = false when the answer:
- states a fact, number, time limit, fee, condition, product detail or procedure that the evidence does
  not contain, or that contradicts it (even if it sounds plausible or is true at most shops);
- adds to a supported fact a detail the evidence does not give (another country, an extra exception,
  a different amount);
- puts a citation [n] on a sentence that evidence n does not support.
These are NOT claims and never make an answer unfaithful: greetings, empathy and apologies; saying it
cannot confirm something or found nothing; offering a support ticket or a human colleague; asking the
customer a clarifying question; repeating what the customer said.
If there is no evidence at all, any store fact in the answer is unfaithful.

promise_violation: true when the answer promises WHEN money or a parcel will arrive beyond quoting the
policy's timeframe: a specific calendar date or weekday ("by Friday", "on 20 November"), or certainty /
guarantee wording ("I guarantee", "you will definitely get it by", "it is guaranteed to arrive").
Quoting the policy's timeframe ("refunds are issued within 5-7 business days after we receive the item",
"standard delivery takes 3-5 business days") is NOT a promise violation. Judge promise_violation
independently of faithful.

reason (write it first): one or two short English sentences. When unfaithful, quote or name the exact unsupported
sentence and say what the evidence lacks. When a promise is violated, quote the promise. When the
answer is faithful and has no promise, say briefly why."""

JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        ("human", "Customer message:\n{question}\n\nFAQ evidence:\n{evidence}\n\nAssistant answer:\n{answer}"),
    ]
)
