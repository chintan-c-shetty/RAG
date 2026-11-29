"""User business logic. Routes call these; no HTTP details here."""

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.security import hash_password, verify_password
from ..db.models import User
from ..schemas.user import UserCreate, UserUpdate


class UserExistsError(Exception):
    """Username or email already taken; `field` says which."""

    def __init__(self, field: str):
        super().__init__(f"{field} already registered")
        self.field = field


class WrongPasswordError(Exception):
    pass


async def _taken_field(
    db: AsyncSession, username: str | None, email: str | None, exclude: User | None = None
) -> str | None:
    """Return "username" or "email" if another user already uses it."""
    conditions = []
    if username is not None:
        conditions.append(User.username == username)
    if email is not None:
        conditions.append(User.email == email)
    if not conditions:
        return None
    query = select(User.username, User.email).where(or_(*conditions))
    if exclude is not None:
        query = query.where(User.user_id != exclude.user_id)
    for other_username, other_email in (await db.execute(query)).all():
        if username is not None and other_username == username:
            return "username"
        if email is not None and other_email == email:
            return "email"
    return None


async def _commit_or_conflict(db: AsyncSession, field_hint: str) -> None:
    """Commit; a unique violation from a concurrent request becomes UserExistsError."""
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        detail = str(exc.orig)
        field = "email" if "uq_users_email" in detail else "username" if "uq_users_username" in detail else field_hint
        raise UserExistsError(field) from exc


async def create_user(db: AsyncSession, data: UserCreate) -> User:
    if field := await _taken_field(db, data.username, data.email):
        raise UserExistsError(field)
    user = User(
        username=data.username,
        email=data.email,
        password_hash=hash_password(data.password),
        date_of_birth=data.date_of_birth,
    )
    db.add(user)
    await _commit_or_conflict(db, "username")
    await db.refresh(user)
    return user


async def authenticate(db: AsyncSession, login: str, password: str) -> User | None:
    """Find an active user by username or email and check the password."""
    login = login.strip()
    user = await db.scalar(
        select(User).where(or_(User.username == login, User.email == login.lower()))
    )
    if user is None or not user.is_active or not verify_password(password, user.password_hash):
        return None
    return user


async def update_user(db: AsyncSession, user: User, data: UserUpdate) -> User:
    changes = data.model_dump(exclude_unset=True, exclude={"new_password", "current_password"})
    changes = {k: v for k, v in changes.items() if v is not None}

    if field := await _taken_field(db, changes.get("username"), changes.get("email"), exclude=user):
        raise UserExistsError(field)

    if data.new_password is not None:
        if not verify_password(data.current_password or "", user.password_hash):
            raise WrongPasswordError()
        user.password_hash = hash_password(data.new_password)

    for field, value in changes.items():
        setattr(user, field, value)

    await _commit_or_conflict(db, "username")
    await db.refresh(user)
    return user
