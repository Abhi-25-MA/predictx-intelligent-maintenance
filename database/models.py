from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from database.connection import Base


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True
    )

    engine_id: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        index=True
    )

    cycle: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    predicted_rul: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    anomaly_flag: Mapped[int] = mapped_column(
        Integer,
        nullable=False
    )

    anomaly_score: Mapped[float] = mapped_column(
        Float,
        nullable=False
    )

    risk_level: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )