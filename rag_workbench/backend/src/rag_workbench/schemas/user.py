import uuid
from datetime import date, datetime
from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    StringConstraints,
    model_validator,
)

Username = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$"),
]
Password = Annotated[str, Field(min_length=8, max_length=128)]


def _check_dob(value: date) -> date:
    if value >= date.today():
        raise ValueError("date of birth must be in the past")
    if value.year < 1900:
        raise ValueError("date of birth must be after 1900")
    return value


DateOfBirth = Annotated[date, AfterValidator(_check_dob)]


def _lower(email: str) -> str:
    return email.lower()


Email = Annotated[EmailStr, AfterValidator(_lower)]


class UserCreate(BaseModel):
    username: Username
    email: Email
    password: Password
    date_of_birth: DateOfBirth


class UserUpdate(BaseModel):
    """Only the fields sent are changed. Changing the password needs the current one."""

    model_config = ConfigDict(extra="forbid")

    username: Username | None = None
    email: Email | None = None
    date_of_birth: DateOfBirth | None = None
    new_password: Password | None = None
    current_password: str | None = None

    @model_validator(mode="after")
    def _password_change_needs_current(self) -> "UserUpdate":
        if self.new_password is not None and not self.current_password:
            raise ValueError("current_password is required to set new_password")
        return self


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user_id: uuid.UUID
    username: str
    email: str
    date_of_birth: date
    is_active: bool
    created_at: datetime
    updated_at: datetime


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int  # seconds
