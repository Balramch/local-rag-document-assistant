import hashlib
import hmac
import secrets

from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException, Request

PASSWORD_ITERATIONS = 600_000


def _get_fernet(secret_key: str) -> Fernet:
    """Derive a Fernet key from the app SECRET_KEY."""
    from hashlib import sha256

    key = sha256(secret_key.encode("utf-8")).digest()
    return Fernet(__import__("base64").urlsafe_b64encode(key))


def encrypt_secret(secret_key: str, plaintext: str) -> str:
    """Encrypt a sensitive string (e.g. API key) with Fernet."""
    return _get_fernet(secret_key).encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_secret(secret_key: str, ciphertext: str) -> str:
    """Decrypt a previously encrypted string."""
    try:
        return (
            _get_fernet(secret_key).decrypt(ciphertext.encode("utf-8")).decode("utf-8")
        )
    except InvalidToken as exc:
        raise ValueError(
            "Unable to decrypt the saved API key. The production SECRET_KEY may "
            "have changed; edit the model profile and save its API key again."
        ) from exc


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = stored_hash.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        expected_digest = bytes.fromhex(digest_hex)
        actual_digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
    except ValueError, TypeError:
        return False

    return hmac.compare_digest(actual_digest, expected_digest)


def create_auth_token() -> str:
    return secrets.token_urlsafe(32)


def hash_auth_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def current_user(request: Request) -> dict:
    """Return the authenticated user stored on the request, or raise 401."""
    user = getattr(request.state, "current_user", None)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def require_admin(request: Request) -> dict:
    """Require an admin user; return the user dict or raise 403."""
    user = current_user(request)
    if user["role"] != "admin":
        raise HTTPException(
            status_code=403,
            detail="Administrator permission is required.",
        )
    return user
