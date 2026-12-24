from config import (
    MAX_HISTORY_MESSAGES,
    MAX_HISTORY_TOKENS,
    estimate_tokens,
)


CHAT_HISTORY_LIMIT_MESSAGE = (
    "This chat has reached its memory limit. Start a new chat to continue."
)


def estimate_history_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(message["content"]) + 4 for message in messages)


def get_history_limit_status(messages: list[dict]) -> dict[str, int | bool]:
    message_count = len(messages)
    estimated_token_count = estimate_history_tokens(messages)
    return {
        "history_limit_reached": (
            message_count + 2 > MAX_HISTORY_MESSAGES
            or estimated_token_count >= MAX_HISTORY_TOKENS
        ),
        "estimated_history_tokens": estimated_token_count,
        "max_history_messages": MAX_HISTORY_MESSAGES,
        "max_history_tokens": MAX_HISTORY_TOKENS,
    }


def get_history_limit_error(
    messages: list[dict],
    incoming_message: str,
    *,
    adds_turn: bool = True,
) -> str | None:
    if len(messages) + 2 > MAX_HISTORY_MESSAGES:
        return CHAT_HISTORY_LIMIT_MESSAGE

    projected_tokens = estimate_history_tokens(messages)
    if adds_turn:
        projected_tokens += estimate_tokens(incoming_message) + 4
    if projected_tokens > MAX_HISTORY_TOKENS or (
        not adds_turn and projected_tokens >= MAX_HISTORY_TOKENS
    ):
        return CHAT_HISTORY_LIMIT_MESSAGE

    return None
