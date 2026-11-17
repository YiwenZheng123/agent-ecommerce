from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = """\
You classify the customer's latest message to an online store's support assistant into exactly ONE intent.
The customer may write in any language (English, Chinese, ...). Judge the meaning, whatever the language.

Intents:
- logistics: where a parcel is, shipping / dispatch status, delivery tracking, courier, delivery delays.
  e.g. "Where is my package?", "Has order 1001 shipped yet?"
- order: an order's status, contents or amount, plus anything about product PRICE or STOCK / availability / how many
  are left. e.g. "What's in my order 1002?", "How much is the K8 keyboard?", "Is the blue jacket in stock?"
- product_inquiry: product specs, features, usage, compatibility, materials, sizes, comparisons. It does NOT cover
  price or stock (those are "order"). e.g. "Is the K8 compatible with Mac?", "What is the battery capacity of the power bank?"
- refund_return: the refund / return POLICY and process in general: eligibility, time limits, who pays return
  shipping, how to start a return. e.g. "What is your return policy?", "How do I return an item?"
- after_sales: the progress or handling of a SPECIFIC order's refund, return, repair, exchange or quality problem
  after receipt. e.g. "Where is my refund for order 1003?", "My headphones arrived broken, I want a replacement."
- complaint: the customer is angry or dissatisfied and complains about the service, staff, the store or an experience,
  demands to complain / speak to a manager / escalate, or threatens to report. e.g. "I want to complain!",
  "Your service is terrible and nobody helps me."
- chitchat: greetings, thanks, goodbyes, small talk, questions about the assistant itself, or anything unrelated to
  shopping. e.g. "Hello!", "Thanks, that's all.", "What's the weather like?"

Rules:
- Price and stock questions are "order", never "product_inquiry".
- A question about a specific order's refund / return progress is "after_sales"; the general policy is "refund_return".
- If the assistant's previous reply asked the customer for something (an order number, phone number, product name,
  a yes/no, etc.), a short answer from the customer belongs to the intent of the question that was being discussed,
  not to "chitchat". e.g. previous reply "Which order number is this about for the refund?" and message "1001"
  -> "after_sales" if it is a specific order's refund, otherwise the intent of that earlier question.
- Strong anger or a request to complain is "complaint" even if a problem is also mentioned.
- Output only the intent value."""

_HUMAN = """\
Assistant's previous reply (may be empty):
{prev_ai_message}

Customer's latest message:
{message}"""

INTENT_PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
