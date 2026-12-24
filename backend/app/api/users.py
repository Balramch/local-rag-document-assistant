from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.app.api.auth import (
    _get_memory,
    normalize_email,
    normalize_name,
    require_admin,
    validate_password,
)
from backend.app.security import hash_password


router = APIRouter(prefix="/api/users", tags=["User management"])


class UserCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str = Field(min_length=3, max_length=254)
    role: Literal["admin", "user"]
    password: str = Field(min_length=12, max_length=1024)


class UserUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=120)
    email: str | None = Field(default=None, max_length=254)
    role: Literal["admin", "user"] | None = None
    password: str | None = Field(default=None, min_length=12, max_length=1024)


@router.get("")
async def list_users(request: Request):
    require_admin(request)
    return {"users": await run_in_threadpool(_get_memory(request).list_users)}


@router.post("", status_code=201)
async def create_user(body: UserCreate, request: Request):
    require_admin(request)
    name = normalize_name(body.name)
    email = normalize_email(body.email)
    validate_password(body.password)
    password_hash = await run_in_threadpool(hash_password, body.password)

    try:
        user = await run_in_threadpool(
            _get_memory(request).create_user,
            name,
            email,
            body.role,
            password_hash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {"user": user}


@router.patch("/{user_id}")
async def update_user(user_id: str, body: UserUpdate, request: Request):
    administrator = require_admin(request)
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=400, detail="At least one field is required.")
    if user_id == administrator["user_id"]:
        if changes.get("role") == "user":
            raise HTTPException(
                status_code=400,
                detail="You cannot remove your own administrator role.",
            )
        if changes.get("password") is not None:
            raise HTTPException(
                status_code=400,
                detail="Use your profile settings to change your own password.",
            )

    name = normalize_name(changes["name"]) if changes.get("name") is not None else None
    email = (
        normalize_email(changes["email"])
        if changes.get("email") is not None
        else None
    )
    password = changes.get("password")
    password_hash = None
    if password is not None:
        validate_password(password)
        password_hash = await run_in_threadpool(hash_password, password)

    try:
        user = await run_in_threadpool(
            _get_memory(request).update_user,
            user_id,
            name,
            email,
            changes.get("role"),
            password_hash,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if user is None:
        raise HTTPException(status_code=404, detail="User not found.")
    if password_hash is not None:
        await run_in_threadpool(
            _get_memory(request).revoke_user_auth_sessions,
            user_id,
        )

    return {"user": user}


@router.delete("/{user_id}")
async def delete_user(user_id: str, request: Request):
    administrator = require_admin(request)
    if user_id == administrator["user_id"]:
        raise HTTPException(
            status_code=400,
            detail="You cannot delete the account you are currently using.",
        )

    try:
        deleted = await run_in_threadpool(_get_memory(request).delete_user, user_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="User not found.")

    return {"user_id": user_id, "message": "User deleted successfully."}
