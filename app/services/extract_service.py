from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.prompts.extraction import EXTRACTION_PROMPT
from app.schemas.extraction import AfterSalesTicket


class ExtractionError(Exception):
    """Raised when structured extraction fails."""


def build_extraction_chain(model: BaseChatModel, method: str) -> Runnable:
    return EXTRACTION_PROMPT | model.with_structured_output(
        AfterSalesTicket, method=method
    )


class ExtractService:
    def __init__(self, chain: Runnable) -> None:
        self._chain = chain

    async def extract(self, text: str) -> AfterSalesTicket:
        try:
            result = await self._chain.ainvoke({"text": text})
        except Exception as exc:
            raise ExtractionError("Failed to extract after-sales ticket.") from exc
        if not isinstance(result, AfterSalesTicket):
            raise ExtractionError("Extraction returned an unexpected result.")
        return result
