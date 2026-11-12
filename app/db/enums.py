"""English API-layer enums mapped to the Chinese ENUM values stored in MySQL."""

from enum import StrEnum
from typing import Self


class _DbEnum(StrEnum):
    def to_db(self) -> str:
        return _DB_VALUES[type(self)][self]

    @classmethod
    def from_db(cls, value: str) -> Self:
        for member, db_value in _DB_VALUES[cls].items():
            if db_value == value:
                return cls(member)
        raise ValueError(f"Unknown {cls.__name__} database value: {value!r}")


class ConversationStatus(_DbEnum):
    in_progress = "in_progress"
    escalated = "escalated"
    closed = "closed"


class TicketType(_DbEnum):
    after_sales = "after_sales"
    complaint = "complaint"
    inquiry = "inquiry"


class TicketStatus(_DbEnum):
    pending = "pending"
    resolved = "resolved"


_DB_VALUES: dict[type[_DbEnum], dict[str, str]] = {
    ConversationStatus: {"in_progress": "进行中", "escalated": "已转人工", "closed": "已结束"},
    TicketType: {"after_sales": "售后", "complaint": "投诉", "inquiry": "咨询"},
    TicketStatus: {"pending": "待处理", "resolved": "已处理"},
}
