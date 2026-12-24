from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.exc import OperationalError, TimeoutError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.core.security import create_access_token
from app.db.session import get_db
from app.schemas.auth import TokenResponse
from app.services.auth import authenticate_user

router = APIRouter()


@router.post(
    "/auth/token",
    tags=["Авторизация"],
    summary="Получение JWT-токена",
)
async def login(
    form: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: Annotated[Session, Depends(get_db)],
) -> TokenResponse:
    try:
        user = await run_in_threadpool(authenticate_user, db, form.username, form.password)
    except (OperationalError, TimeoutError) as exc:
        raise HTTPException(
            status_code=503,
            detail="База данных недоступна",
        ) from exc

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Неверный логин или пароль",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return TokenResponse(
        access_token=create_access_token(
            subject=user.username,
            role=user.role,
        )
    )
