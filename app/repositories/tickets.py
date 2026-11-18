from dataclasses import dataclass
from datetime import date

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.enums import ConversationStatus, TicketStatus, TicketType
from app.db.models import Conversation, Ticket

MAX_DAILY_TICKETS = 999


class TicketLimitError(Exception):
    """Raised when the daily ticket sequence would exceed 999."""


@dataclass(frozen=True)
class TicketRecord:
    ticket_no: str
    ticket_type: TicketType
    status: TicketStatus
    order_id: str | None = None
    refund_reason: str | None = None


def _to_record(row: Ticket) -> TicketRecord:
    return TicketRecord(
        ticket_no=row.ticket_no,
        ticket_type=TicketType.from_db(row.ticket_type),
        status=TicketStatus.from_db(row.status),
        order_id=row.order_id,
        refund_reason=row.refund_reason,
    )


class TicketRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def find_pending(self, conversation_id: int, ticket_type: TicketType) -> TicketRecord | None:
        stmt = (
            select(Ticket)
            .where(
                Ticket.conversation_id == conversation_id,
                Ticket.ticket_type == ticket_type.to_db(),
                Ticket.status == TicketStatus.pending.to_db(),
                Ticket.refund_reason.is_(None),
            )
            .order_by(Ticket.ticket_no)
            .limit(1)
        )
        async with self._session_factory() as session:
            row = (await session.execute(stmt)).scalar_one_or_none()
        return _to_record(row) if row else None

    async def find_pending_refund(self, conversation_id: int, order_id: str) -> TicketRecord | None:
        stmt = (
            select(Ticket)
            .where(
                Ticket.conversation_id == conversation_id,
                Ticket.order_id == order_id,
                Ticket.refund_reason.is_not(None),
                Ticket.status == TicketStatus.pending.to_db(),
            )
            .order_by(Ticket.ticket_no)
            .limit(1)
        )
        async with self._session_factory() as session:
            row = (await session.execute(stmt)).scalar_one_or_none()
        return _to_record(row) if row else None

    async def _next_ticket_no(self, session: AsyncSession, day: date) -> str:
        prefix = f"T{day:%Y%m%d}"
        stmt = select(func.max(Ticket.ticket_no)).where(Ticket.ticket_no.like(f"{prefix}%"))
        latest = (await session.execute(stmt)).scalar_one_or_none()
        sequence = int(latest[len(prefix) :]) + 1 if latest else 1
        if sequence > MAX_DAILY_TICKETS:
            raise TicketLimitError(f"Daily ticket limit of {MAX_DAILY_TICKETS} reached for {day.isoformat()}")
        return f"{prefix}{sequence:03d}"

    async def _create_once(
        self,
        conversation_id: int,
        description: str,
        ticket_type: TicketType,
        day: date,
        order_id: str | None,
        refund_reason: str | None,
    ) -> TicketRecord:
        async with self._session_factory() as session:
            ticket_no = await self._next_ticket_no(session, day)
            ticket = Ticket(
                ticket_no=ticket_no,
                conversation_id=conversation_id,
                description=description,
                ticket_type=ticket_type.to_db(),
                status=TicketStatus.pending.to_db(),
                order_id=order_id,
                refund_reason=refund_reason,
            )
            session.add(ticket)
            await session.execute(
                update(Conversation)
                .where(Conversation.id == conversation_id)
                .values(status=ConversationStatus.escalated.to_db())
            )
            await session.commit()
            return _to_record(ticket)

    async def create(
        self,
        conversation_id: int,
        description: str,
        ticket_type: TicketType,
        *,
        today: date | None = None,
        order_id: str | None = None,
        refund_reason: str | None = None,
    ) -> TicketRecord:
        """Create a ticket and escalate the conversation in one transaction; retry once on a number collision."""
        day = today or date.today()
        try:
            return await self._create_once(conversation_id, description, ticket_type, day, order_id, refund_reason)
        except IntegrityError:
            return await self._create_once(conversation_id, description, ticket_type, day, order_id, refund_reason)
