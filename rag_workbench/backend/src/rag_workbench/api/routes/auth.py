from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from ...config import settings
from ...core.security import create_access_token
from ...schemas.user import Token, UserCreate, UserRead
from ...services import users as user_service
from ..deps import DB

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/signup", response_model=UserRead, status_code=status.HTTP_201_CREATED)
async def signup(data: UserCreate, db: DB):
    """Register with username, email, password and date of birth."""
    try:
        return await user_service.create_user(db, data)
    except user_service.UserExistsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from None


@router.post("/login", response_model=Token)
async def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], db: DB):
    """Log in with username **or** email plus password (form fields `username`, `password`)."""
    user = await user_service.authenticate(db, form.username, form.password)
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username/email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return Token(
        access_token=create_access_token(user.user_id),
        expires_in=settings.access_token_minutes * 60,
    )
