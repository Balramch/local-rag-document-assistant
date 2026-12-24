from backend.app.chat_limits import (
    CHAT_HISTORY_LIMIT_MESSAGE,
    get_history_limit_error,
    get_history_limit_status,
)
from config import MAX_HISTORY_MESSAGES, MAX_HISTORY_TOKENS


def test_history_limit_reserves_space_for_a_complete_turn():
    history_that_fits = [
        {"content": "Previous message."}
        for _ in range(MAX_HISTORY_MESSAGES - 2)
    ]
    history_without_room = [
        *history_that_fits,
        {"content": "One more message."},
    ]

    assert get_history_limit_status(history_that_fits)["history_limit_reached"] is False
    assert get_history_limit_error(history_that_fits, "Next question.") is None
    assert get_history_limit_status(history_without_room)["history_limit_reached"] is True
    assert (
        get_history_limit_error(history_without_room, "Next question.")
        == CHAT_HISTORY_LIMIT_MESSAGE
    )


def test_history_and_incoming_question_respect_token_budget():
    oversized_history = [
        {"content": "x" * (MAX_HISTORY_TOKENS * 4)}
    ]

    assert get_history_limit_status(oversized_history)["history_limit_reached"] is True
    assert (
        get_history_limit_error([], "x" * (MAX_HISTORY_TOKENS * 4))
        == CHAT_HISTORY_LIMIT_MESSAGE
    )
