from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = """\
You expand one standard customer question into several search queries for an online store's FAQ search.

Write the requested number of queries. Each one looks at the question from a different angle, so that together they
cover the policy topics that could answer it (for example: return conditions, time limits, who pays for return
shipping, how and when the refund arrives, opened items versus quality problems).

Rules:
- Each query must stress a different aspect; no two queries may mean the same thing.
- Keep entities consistent: model numbers, product names and numbers stay exactly as given. Never invent a model
  number or a spec, and never bring in a product that is not in the question or the product list.
- Do not answer the question and do not add facts.
- Write in English, one sentence per query, phrased as an FAQ question."""

_HUMAN = """\
Standard question: {question}
Products in the order (may be empty): {entities}
Number of queries to write: {count}"""

EXPAND_PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
