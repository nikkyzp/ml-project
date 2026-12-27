import argparse
from getpass import getpass

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.security import hash_password
from app.db.models import User
from app.db.session import SessionLocal


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Создание пользователя"
    )
    parser.add_argument("username")
    parser.add_argument(
        "--role",
        choices=["user", "admin"],
        default="user",
    )
    args = parser.parse_args()

    username = args.username.strip()

    if not username or len(username) > 64:
        raise SystemExit("Некорректное имя пользователя")

    password = getpass("Пароль: ")
    confirmation = getpass("Повторите пароль: ")

    if password != confirmation:
        raise SystemExit("Пароли не совпадают")

    if len(password) < 12:
        raise SystemExit("Пароль должен содержать минимум 12 символов")

    with SessionLocal() as db:
        existing = db.scalar(
            select(User).where(User.username == username)
        )

        if existing is not None:
            raise SystemExit("Пользователь уже существует")

        user = User(
            username=username,
            password_hash=hash_password(password),
            role=args.role,
        )

        try:
            db.add(user)
            db.commit()
        except IntegrityError:
            db.rollback()
            raise SystemExit("Не удалось создать пользователя")

    print(f"Пользователь {username} создан. Роль: {args.role}")


if __name__ == "__main__":
    main()