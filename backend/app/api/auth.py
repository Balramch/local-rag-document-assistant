import re
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.app.memory import ChatMemory
from backend.app.security import (
    create_auth_token,
    hash_auth_token,
    hash_password,
    verify_password,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])

PASSWORD_MIN_LENGTH = 12
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SESSION_LIFETIME = timedelta(days=7)
_DUMMY_PASSWORD_HASH = hash_password("invalid-login-timing-protection")


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=1024)


class SetupRequest(Credentials):
    name: str = Field(min_length=1, max_length=120)


class SignupRequest(Credentials):
    name: str = Field(min_length=1, max_length=120)


class ProfileUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    email: str | None = Field(default=None, max_length=254)
    current_password: str | None = Field(default=None, max_length=1024)
    new_password: str | None = Field(default=None, max_length=1024)


def normalize_email(email: str) -> str:
    normalized = email.strip().casefold()
    if not EMAIL_PATTERN.fullmatch(normalized):
        raise HTTPException(
            status_code=400, detail="A valid email address is required."
        )
    return normalized


def _get_memory(request: Request) -> ChatMemory:
    memory = getattr(request.app.state, "chat_memory", None)
    if memory is None:
        raise HTTPException(
            status_code=503,
            detail="Chat memory store is not initialized.",
        )
    return memory


def _bearer_token(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.casefold() != "bearer" or not token.strip():
        raise HTTPException(status_code=401, detail="Authentication required.")
    return token.strip()


def normalize_name(name: str) -> str:
    normalized = name.strip()
    if not normalized:
        raise HTTPException(status_code=400, detail="Name cannot be empty.")
    return normalized


def validate_password(password: str) -> None:
    if len(password) < PASSWORD_MIN_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Password must be at least {PASSWORD_MIN_LENGTH} characters.",
        )


def current_user(request: Request) -> dict:
    user = getattr(request.state, "current_user", None)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def require_admin(request: Request) -> dict:
    user = current_user(request)
    if user["role"] != "admin":
        raise HTTPException(
            status_code=403,
            detail="Administrator permission is required.",
        )
    return user


async def _issue_token(memory, user: dict) -> str:
    token = create_auth_token()
    expires_at = (datetime.now(UTC) + SESSION_LIFETIME).isoformat()
    await run_in_threadpool(
        memory.create_auth_session,
        hash_auth_token(token),
        user["user_id"],
        expires_at,
    )
    return token


@router.get("/setup-status")
async def setup_status(request: Request):
    memory = _get_memory(request)
    user_count = await run_in_threadpool(memory.user_count)
    return {"setup_required": user_count == 0}


@router.post("/setup", status_code=201)
async def setup_first_admin(body: SetupRequest, request: Request):
    memory = _get_memory(request)
    name = normalize_name(body.name)
    email = normalize_email(body.email)
    validate_password(body.password)
    password_hash = await run_in_threadpool(hash_password, body.password)

    try:
        user = await run_in_threadpool(
            memory.create_first_admin,
            name,
            email,
            password_hash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    token = await _issue_token(memory, user)
    return {"token": token, "user": user}


@router.post("/login")
async def login(body: Credentials, request: Request):
    memory = _get_memory(request)
    email = normalize_email(body.email)
    user = await run_in_threadpool(memory.get_user_by_email, email)
    password_hash = user["password_hash"] if user else _DUMMY_PASSWORD_HASH
    valid_password = await run_in_threadpool(
        verify_password,
        body.password,
        password_hash,
    )
    if user is None or not valid_password:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    public_user = memory._public_user(user)
    token = await _issue_token(memory, public_user)
    return {"token": token, "user": public_user}


@router.post("/signup", status_code=201)
async def signup(body: SignupRequest, request: Request):
    """Create a new user account. Open to the public."""
    memory = _get_memory(request)

    # If no users exist yet, this is the first account -> use setup flow
    user_count = await run_in_threadpool(memory.user_count)
    if user_count == 0:
        name = normalize_name(body.name)
        email = normalize_email(body.email)
        validate_password(body.password)
        password_hash = await run_in_threadpool(hash_password, body.password)
        try:
            user = await run_in_threadpool(
                memory.create_first_admin,
                name,
                email,
                password_hash,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        token = await _issue_token(memory, user)
        return {"token": token, "user": user}

    # Otherwise, create a regular user account
    name = normalize_name(body.name)
    email = normalize_email(body.email)
    validate_password(body.password)

    existing = await run_in_threadpool(memory.get_user_by_email, email)
    if existing:
        raise HTTPException(
            status_code=409, detail="An account with this email already exists."
        )

    password_hash = await run_in_threadpool(hash_password, body.password)
    try:
        user = await run_in_threadpool(
            memory.create_user,
            name,
            email,
            "user",
            password_hash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    # Auto-log in after successful signup
    public_user = memory._public_user(user)
    token = await _issue_token(memory, public_user)
    return {"token": token, "user": public_user}


@router.get("/me")
async def get_current_user(request: Request):
    return current_user(request)


@router.patch("/me")
async def update_current_user(body: ProfileUpdate, request: Request):
    user = current_user(request)
    memory = _get_memory(request)
    changes = body.model_dump(exclude_unset=True)

    name = normalize_name(changes["name"]) if changes.get("name") is not None else None
    email = (
        normalize_email(changes["email"]) if changes.get("email") is not None else None
    )

    new_password = changes.get("new_password")
    current_password = changes.get("current_password")
    if new_password is not None:
        validate_password(new_password)
        if not current_password:
            raise HTTPException(
                status_code=400,
                detail="Current password is required to change your password.",
            )
        stored_hash = await run_in_threadpool(
            memory.get_user_password_hash,
            user["user_id"],
        )
        if stored_hash is None or not await run_in_threadpool(
            verify_password,
            current_password,
            stored_hash,
        ):
            raise HTTPException(
                status_code=400, detail="Current password is incorrect."
            )
        password_hash = await run_in_threadpool(hash_password, new_password)
    else:
        if current_password is not None:
            raise HTTPException(
                status_code=400,
                detail="A new password is required with the current password.",
            )
        password_hash = None

    try:
        updated = await run_in_threadpool(
            memory.update_user,
            user["user_id"],
            name,
            email,
            None,
            password_hash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="User not found.")

    if password_hash is not None:
        token = _bearer_token(request)
        await run_in_threadpool(
            memory.revoke_user_auth_sessions,
            user["user_id"],
            hash_auth_token(token),
        )

    return updated


@router.post("/logout")
async def logout(request: Request):
    current_user(request)
    token = _bearer_token(request)
    await run_in_threadpool(
        _get_memory(request).revoke_auth_session,
        hash_auth_token(token),
    )
    return {"message": "Signed out successfully."}
