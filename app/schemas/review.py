from typing import Annotated

from pydantic import BaseModel, StringConstraints


class ApproveRequest(BaseModel):
    approved_answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
