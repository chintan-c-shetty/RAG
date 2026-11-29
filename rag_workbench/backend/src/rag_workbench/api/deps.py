from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.security import decode_access_token
from ..db.models import User
from ..db.session import get_db

# tokenUrl makes Swagger's "Authorize" button log in through /auth/login.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

DB = Annotated[AsyncSession, Depends(get_db)]

_unauthorized = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Invalid or expired token",
    headers={"WWW-Authenticate": "Bearer"},
)


async def get_current_user(db: DB, token: Annotated[str, Depends(oauth2_scheme)]) -> User:
    try:
        user_id = decode_access_token(token)
    except jwt.InvalidTokenError:
        raise _unauthorized from None
    user = await db.get(User, user_id)
    if user is None or not user.is_active:
        raise _unauthorized
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
