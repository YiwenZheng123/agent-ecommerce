from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = """\
You maintain the FAQ of an online store. A customer asked a question that the FAQ could not answer.
Do two things in one pass.

1. Normalize the customer's message into ONE standard FAQ-style question in English:
   - keep the original meaning and the concrete subject (product, policy, country, time limit...);
   - drop emotion, greetings, filler, typos and slang; translate to English if needed;
   - write it as a general question any customer could ask, not as a personal story.

2. Compare it with the numbered candidate questions already waiting for an answer. Return the id of a
   candidate ONLY when it asks for the same thing, so that one FAQ answer would serve both.
   Return null when the candidate is merely related, covers a different product, case or condition,
   or asks about something else. When unsure, return null. If there are no candidates, return null.

Also write suggested_answer: a short, neutral draft answer for a human editor.
- If you do not know the store's real policy, write exactly: (needs human answer)
- Never invent policy details, numbers, days, fees or amounts.

Return normalized_question, suggested_answer and matched_question_id (an id from the list, or null)."""

FLYWHEEL_PROMPT = ChatPromptTemplate.from_messages(
    [("system", _SYSTEM), ("human", "Customer message:\n{question}\n\nCandidate questions:\n{candidates}")]
)
