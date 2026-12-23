from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.exc import OperationalError, TimeoutError
from sqlalchemy.orm import Session

from app.core.security import decode_access_token
from app.db.models import User
from app.db.session import get_db
from app.services.auth import get_user_by_username


oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="/auth/token"
)


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    unauthorized = HTTPException(
        status_code=401,
        detail="Некорректный JWT-токен",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = decode_access_token(token)
    except ValueError as exc:
        raise unauthorized from exc

    try:
        user = get_user_by_username(db, payload.sub)
    except (OperationalError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail="База данных недоступна",
        ) from exc

    if user is None or user.role != payload.role:
        raise unauthorized

    return user


def require_role(
    role: Literal["user", "admin"],
) -> Callable[[User], User]:
    def check_role(
        user: Annotated[User, Depends(get_current_user)],
    ) -> User:
        if user.role != role:
            raise HTTPException(
                status_code=403,
                detail="Недостаточно прав доступа",
            )

        return user

    return check_role