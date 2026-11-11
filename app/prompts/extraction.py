from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = """\
You extract a structured after-sales ticket from a customer's message.

Rules:
- Use only information stated in the customer's text. Never invent or guess anything.
- order_id: copy it exactly as written; use null if the text does not state one.
- reason: use null if the customer gave no reason.
- List every key field the customer did not provide in missing_fields (e.g. "order_id").
- The customer's text may be in any language, but write all output text fields in English.
"""

EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _SYSTEM), ("human", "{text}")]
)
