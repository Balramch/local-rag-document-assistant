import { ArrowUp } from "lucide-react";
import { useRef, useImperativeHandle } from "react";

export function ChatComposer({
  input,
  setInput,
  isSending,
  chatLimitReached = false,
  isUploading,
  onSend,
  searchMode,
  setSearchMode,
  textareaRef,
}) {
  const composerRef = useRef(null);

  useImperativeHandle(textareaRef, () => ({
    focus: () => {
      composerRef.current?.focus();
    },
    setValue: (value) => {
      if (composerRef.current) {
        composerRef.current.value = value;
        composerRef.current.dispatchEvent(new Event("input", { bubbles: true }));
      }
    },
  }));

  return (
    <form className="composer" onSubmit={onSend}>
      {isSending ? (
        <div className="composer-skeleton">
          <div className="skeleton-mode-selector" />
          <div className="skeleton-send-button" />
        </div>
      ) : (
        <>
          <textarea
            ref={composerRef}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder={
              chatLimitReached
                ? "Start a new chat to continue."
                : "Ask anything about your documents..."
            }
            rows={1}
            disabled={chatLimitReached}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                onSend(event);
              }
            }}
          />

          <div className="composer-footer">
            <div className="composer-tools">
              <div className="mode-selector">
                <span>Retrieval</span>
                <select
                  value={searchMode}
                  onChange={(event) => setSearchMode(event.target.value)}
                  disabled={chatLimitReached}
                  aria-label="Retrieval mode"
                >
                  <option value="mmr">MMR</option>
                  <option value="similarity">Similarity</option>
                </select>
              </div>
            </div>

            <button
              type="submit"
              className="send-button"
              disabled={
                !input.trim() ||
                isSending ||
                isUploading ||
                chatLimitReached
              }
              aria-label="Send message"
            >
              <ArrowUp size={19} />
            </button>
          </div>
        </>
      )}
    </form>
  );
}

export default ChatComposer;
