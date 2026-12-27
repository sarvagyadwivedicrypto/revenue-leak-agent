"""Save cases and the salesman's decisions.

Uses a SQLite file by default. Set DATABASE_URL to use PostgreSQL instead.
"""

import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import JSON, DateTime, Float, String, Text, UniqueConstraint, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .config import ROOT
from .investigate import Case
from .messages import fill

STATUSES = ("pending", "approved", "rejected")


class Base(DeclarativeBase):
    pass


class CaseRow(Base):
    __tablename__ = "cases"
    __table_args__ = (UniqueConstraint("dataset", "party", "kind", "started"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset: Mapped[str] = mapped_column(String(50))
    party: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(20))
    started: Mapped[str] = mapped_column(String(10))
    as_of: Mapped[str] = mapped_column(String(10))
    monthly_loss: Mapped[float] = mapped_column(Float)
    cause: Mapped[str] = mapped_column(String(30))
    confidence: Mapped[str] = mapped_column(String(10))
    summary: Mapped[str] = mapped_column(Text)
    question: Mapped[str] = mapped_column(Text)
    evidence: Mapped[dict] = mapped_column(JSON)
    message_en: Mapped[str] = mapped_column(Text)
    message_hi: Mapped[str] = mapped_column(Text)
    written_by: Mapped[str] = mapped_column(String(10))
    status: Mapped[str] = mapped_column(String(10), default="pending")
    final_message: Mapped[str | None] = mapped_column(Text, default=None)
    note: Mapped[str | None] = mapped_column(Text, default=None)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    def as_dict(self) -> dict:
        row = {c.name: getattr(self, c.name) for c in self.__table__.columns}
        row["decided_at"] = self.decided_at.isoformat() if self.decided_at else None
        return row


class Store:
    def __init__(self, url: str | None = None):
        load_dotenv()
        url = url or os.getenv("DATABASE_URL") or f"sqlite:///{(ROOT / 'leaks.db').as_posix()}"
        self.engine = create_engine(url)
        Base.metadata.create_all(self.engine)

    def save(self, dataset: str, as_of: str, cases: list[Case]) -> dict:
        """Add new cases, refresh pending ones, and never touch a decided case.

        Pending cases that are no longer found are removed, so the list always
        matches the latest run.
        """
        counts = {"new": 0, "updated": 0, "kept_decision": 0, "removed": 0}
        with Session(self.engine) as db, db.begin():
            old = {
                (r.party, r.kind, r.started): r
                for r in db.scalars(select(CaseRow).where(CaseRow.dataset == dataset))
            }
            seen = set()
            for case in cases:
                f = case.finding
                key = (f.party, f.kind, str(f.started.date()))
                seen.add(key)
                row = old.get(key)
                if row is not None and row.status != "pending":
                    counts["kept_decision"] += 1
                    continue
                if row is None:
                    row = CaseRow(dataset=dataset, party=key[0], kind=key[1], started=key[2])
                    db.add(row)
                    counts["new"] += 1
                else:
                    counts["updated"] += 1
                row.as_of, row.monthly_loss = as_of, round(f.monthly_loss, 2)
                row.cause, row.confidence = case.cause, case.confidence
                row.summary, row.question, row.evidence = case.summary, case.question, case.evidence
                row.message_en = fill(case.message_en, f.party)
                row.message_hi = fill(case.message_hi, f.party)
                row.written_by = case.written_by
            for key, row in old.items():
                if key not in seen and row.status == "pending":
                    db.delete(row)
                    counts["removed"] += 1
        return counts

    def cases(self, dataset: str | None = None, status: str | None = None) -> list[dict]:
        query = select(CaseRow).order_by(CaseRow.monthly_loss.desc(), CaseRow.id)
        if dataset:
            query = query.where(CaseRow.dataset == dataset)
        if status:
            query = query.where(CaseRow.status == status)
        with Session(self.engine) as db:
            return [row.as_dict() for row in db.scalars(query)]

    def case(self, case_id: int) -> dict:
        with Session(self.engine) as db:
            row = db.get(CaseRow, case_id)
            if row is None:
                raise KeyError(f"No case with id {case_id}")
            return row.as_dict()

    def decide(self, case_id: int, status: str, message: str | None = None,
               note: str | None = None) -> dict:
        """Record the salesman's choice. Nothing is ever sent from here."""
        if status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        with Session(self.engine) as db, db.begin():
            row = db.get(CaseRow, case_id)
            if row is None:
                raise KeyError(f"No case with id {case_id}")
            if status == "approved":
                text = (message if message is not None else row.message_en).strip()
                if not text:
                    raise ValueError("An approved message cannot be empty")
                row.final_message = text
            else:
                row.final_message = None
            row.status, row.note = status, note
            row.decided_at = None if status == "pending" else datetime.now(timezone.utc)
            db.flush()
            return row.as_dict()
