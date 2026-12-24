from backend.app.api.chat import _sse_data_event


def test_sse_data_event_preserves_newlines_in_answer_tokens():
    event = _sse_data_event("First line\n\nSecond line")

    assert event == 'data: "First line\\n\\nSecond line"\n\n'
