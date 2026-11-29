import uuid

from sqlalchemy import Boolean, Column, Date, DateTime, String, UniqueConstraint, Uuid, func, true
from sqlalchemy.orm import relationship

from ..base import Base


class User(Base):
    __tablename__ = "users"

    user_id       = Column(Uuid, primary_key=True, default=uuid.uuid4)
    username      = Column(String(50), nullable=False)
    email         = Column(String(255), nullable=False)  # stored lower-case
    password_hash = Column(String(255), nullable=False)
    date_of_birth = Column(Date, nullable=False)
    is_active     = Column(Boolean, nullable=False, default=True, server_default=true())
    created_at    = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at    = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())

    # Deleting a user deletes their KBs (and, through them, documents and chunks).
    knowledge_bases = relationship("KnowledgeBase", back_populates="user", cascade="all, delete-orphan", passive_deletes=True)

    __table_args__ = (
        UniqueConstraint("username", name="uq_users_username"),
        UniqueConstraint("email", name="uq_users_email"),
    )
