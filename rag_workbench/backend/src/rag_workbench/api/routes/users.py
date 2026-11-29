from fastapi import APIRouter, HTTPException, status

from ...schemas.user import UserRead, UserUpdate
from ...services import users as user_service
from ..deps import DB, CurrentUser

router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me", response_model=UserRead)
async def read_me(user: CurrentUser):
    """The logged-in user's profile."""
    return user


@router.patch("/me", response_model=UserRead)
async def update_me(data: UserUpdate, user: CurrentUser, db: DB):
    """Edit username, email, date of birth, or password (send only what changes)."""
    try:
        return await user_service.update_user(db, user, data)
    except user_service.UserExistsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from None
    except user_service.WrongPasswordError:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="current_password is incorrect") from None
