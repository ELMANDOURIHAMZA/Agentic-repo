from urllib.parse import unquote, urlsplit

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import User, UserRole
from app.security.auth import read_auth_token


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    token = request.cookies.get("auth_token")
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required"
        )
    payload = read_auth_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required"
        )
    user = db.get(User, int(payload["user_id"]))
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required"
        )
    if int(payload.get("sv", 0)) != user.session_version:  # session révoquée (déconnexion)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required"
        )
    return user


def get_optional_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    try:
        return get_current_user(request, db)
    except HTTPException as exc:
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            return None
        raise


def is_html_request(request: Request) -> bool:
    return "application/json" not in request.headers.get("accept", "")


def safe_next_path(value: str | None) -> str:
    if not value or any(ord(char) < 32 or ord(char) == 127 for char in value):
        return "/"
    decoded = unquote(value)
    if (
        any(ord(char) < 32 or ord(char) == 127 for char in decoded)
        or not decoded.startswith("/")
        or decoded.startswith("//")
        or "\\" in decoded
    ):
        return "/"
    try:
        parsed = urlsplit(decoded)
    except ValueError:
        return "/"
    if parsed.scheme or parsed.netloc:
        return "/"
    return value


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != UserRole.ADMIN:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
    return user


def require_candidate(user: User = Depends(get_current_user)) -> User:
    if user.role != UserRole.CANDIDATE:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
    return user
