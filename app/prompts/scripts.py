_CHITCHAT = (
    "Hi! I'm {agent_name}, your shopping assistant at {shop_name}. "
    "I can help with orders, shipping, returns and product questions. "
    "What can I do for you?"
)

COMPLAINT_REPLY = (
    "I'm really sorry about your experience, and I understand how frustrating "
    "this must be. You can talk to a human agent right away, or create a ticket "
    "so our team can look into it and follow up. Please choose an option below."
)

FALLBACK_REPLY = (
    "Sorry, I couldn't find reliable information to answer that, so I'd rather "
    "not guess. You can rephrase your question, or talk to a human agent or "
    "create a ticket using the options below."
)

OTHER_REPLY = (
    "Sorry, I'm not sure I understood that. I can help with orders, shipping, returns "
    "and refunds, and product questions. Could you tell me a bit more about what you need?"
)

HUMAN_OPTIONS_ORDER = ("refund", "human", "ticket")


def chitchat_reply(shop_name: str, agent_name: str) -> str:
    return _CHITCHAT.format(agent_name=agent_name, shop_name=shop_name)
