from typing import Annotated

from pydantic import BaseModel, StringConstraints


class ApproveRequest(BaseModel):
    approved_answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    # The reviewer's rewrite of the question (spec 4); None keeps the normalizer's wording.
    normalized_question: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)] | None
    ) = None
