import { useEffect, useRef, useState } from "react";

import {
  Bot,
  User,
  Copy,
  Reply,
  ThumbsUp,
  ThumbsDown,
  Circle,
  Check,
  Pencil,
  Save,
  ChevronDown,
  ChevronRight,
  FileText,
} from "lucide-react";

function renderInlineText(text, keyPrefix) {
  return text.split(/(`[^`]+`|\*\*.*?\*\*|\*[^*]+\*)/g).map((part, index) => {
    const key = `${keyPrefix}-${index}`;
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={key}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`")) {
      return <code key={key}>{part.slice(1, -1)}</code>;
    }
    if (part.startsWith("*") && part.endsWith("*")) {
      return <em key={key}>{part.slice(1, -1)}</em>;
    }
    return part;
  });
}

async function copyToClipboard(text) {
  // Try modern clipboard API first
  if (navigator.clipboard && navigator.clipboard.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      // Fall through to fallback
    }
  }

  // Fallback: use document.execCommand for older/less secure browsers
  try {
    const textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.style.position = "fixed";
    textarea.style.left = "-9999px";
    textarea.style.top = "-9999px";
    document.body.appendChild(textarea);
    textarea.focus();
    textarea.select();
    const success = document.execCommand("copy");
    document.body.removeChild(textarea);
    if (!success) {
      throw new Error("execCommand copy failed");
    }
  } catch (execErr) {
    throw new Error("Clipboard is not available in this browser.");
  }
}

function stripMarkdown(text) {
  return text
    // Remove code blocks ```...```
    .replace(/```[\s\S]*?```/g, "")
    // Remove inline code `...`
    .replace(/`([^`]+)`/g, "$1")
    // Remove bold **...** or __...__
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/__([^_]+)__/g, "$1")
    // Remove italic *...* or _..._
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/_([^_]+)_/g, "$1")
    // Remove headings # ... ## ... ### ...
    .replace(/^#{1,6}\s+/gm, "")
    // Remove blockquotes > ...
    .replace(/^>\s+/gm, "")
    // Remove horizontal rules --- or ***
    .replace(/^[-*]{3,}\s*$/gm, "")
    // Remove list markers - or * or 1. ...
    .replace(/^[\s]*[-*+]\s+/gm, "")
    .replace(/^[\s]*\d+\.\s+/gm, "")
    // Collapse multiple blank lines
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function formatLatency(totalMs) {
  if (totalMs == null) return null;
  if (totalMs < 1000) return `${Math.round(totalMs)}ms`;
  return `${(totalMs / 1000).toFixed(2)}s`;
}

function renderAssistantAnswer(content) {
  // Ensure content is a string to prevent [object Object] display.
  // content may occasionally arrive as an object (e.g. a malformed SSE
  // payload); extract meaningful text instead of String(obj) which yields
  // "[object Object]".
  let text = "";
  if (content == null) {
    text = "";
  } else if (typeof content === "string") {
    text = content;
  } else if (typeof content === "object") {
    if (typeof content.content === "string") {
      text = content.content;
    } else if (typeof content.answer === "string") {
      text = content.answer;
    } else if (typeof content.text === "string") {
      text = content.text;
    } else {
      text = "[No renderable content]";
    }
  } else {
    text = String(content);
  }
  const blocks = [];
  const lines = text.split(/\r?\n/);
  let codeLines = [];
  let inCodeBlock = false;

  lines.forEach((line, index) => {
    if (line.trim().startsWith("```")) {
      if (inCodeBlock) {
        blocks.push(
          <pre className="answer-code-block" key={`code-${index}`}>
            <code>{codeLines.join("\n")}</code>
          </pre>
        );
        codeLines = [];
      }
      inCodeBlock = !inCodeBlock;
      return;
    }

    if (inCodeBlock) {
      codeLines.push(line);
      return;
    }

    const heading = line.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      const HeadingTag = `h${heading[1].length}`;
      blocks.push(
        <HeadingTag className="answer-heading" key={`heading-${index}`}>
          {renderInlineText(heading[2], `heading-${index}`)}
        </HeadingTag>
      );
      return;
    }

    const bullet = line.match(/^\s*[-*•]\s+(.+)$/);
    if (bullet) {
      blocks.push(
        <div className="answer-list-item" key={`bullet-${index}`}>
          <Circle className="answer-list-icon" size={8} aria-hidden="true" />
          <span>{renderInlineText(bullet[1], `bullet-${index}`)}</span>
        </div>
      );
      return;
    }

    const orderedItem = line.match(/^\s*(\d+)[.)]\s+(.+)$/);
    if (orderedItem) {
      blocks.push(
        <div className="answer-list-item" key={`ordered-${index}`}>
          <span className="answer-list-number">{orderedItem[1]}.</span>
          <span>{renderInlineText(orderedItem[2], `ordered-${index}`)}</span>
        </div>
      );
      return;
    }

    const quote = line.match(/^\s*>\s?(.*)$/);
    if (quote) {
      blocks.push(
        <blockquote className="answer-quote" key={`quote-${index}`}>
          {renderInlineText(quote[1], `quote-${index}`)}
        </blockquote>
      );
      return;
    }

    if (line.trim() === "---" || line.trim() === "***") {
      blocks.push(<hr className="answer-divider" key={`divider-${index}`} />);
      return;
    }

    if (line.trim()) {
      blocks.push(
        <p key={`paragraph-${index}`}>
          {renderInlineText(line, `paragraph-${index}`)}
        </p>
      );
    }
  });

  if (inCodeBlock) {
    blocks.push(
      <pre className="answer-code-block" key="unfinished-code">
        <code>{codeLines.join("\n")}</code>
      </pre>
    );
  }

  return blocks;
}

export function Message({
  message,
  streaming,
  latency,
  onReplyWith,
  onEditMessage,
  canEdit = false,
  replyContext,
  isRepliedTo,
  sources = [],
}) {
  const isAssistant = message.role === "assistant";
  // Defensive: `sources` must always be an array. If a message arrives with a
  // non-array sources value (null/object/string), fall back to [] so the
  // chat rendering never crashes on "sources.map is not a function".
  const safeSources = Array.isArray(sources) ? sources : [];
  const uniqueSources = Array.from(
    new Map(
      safeSources.map((source) => [
        `${String(source.name || "")}\u0000${String(source.description || "")}\u0000${String(source.content || "")}`,
        source,
      ])
    ).values()
  );
  const [rating, setRating] = useState(null);
  const [copyStatus, setCopyStatus] = useState("");
  const [sourcesExpanded, setSourcesExpanded] = useState(true);
  const [isEditing, setIsEditing] = useState(false);
  const [editedContent, setEditedContent] = useState(message.content);
  const [isSavingEdit, setIsSavingEdit] = useState(false);
  const [editError, setEditError] = useState("");
  const copyTimer = useRef(null);
  const replyPreview = replyContext
    ? stripMarkdown(replyContext.content)
    : "";

  useEffect(
    () => () => {
      window.clearTimeout(copyTimer.current);
    },
    []
  );

  function showCopyStatus(status) {
    window.clearTimeout(copyTimer.current);
    setCopyStatus(status);
    copyTimer.current = window.setTimeout(() => setCopyStatus(""), 1600);
  }

  function startEditing() {
    setEditedContent(message.content);
    setEditError("");
    setIsEditing(true);
  }

  function cancelEditing() {
    setEditedContent(message.content);
    setEditError("");
    setIsEditing(false);
  }

  async function saveEditedMessage(event) {
    event.preventDefault();
    const content = editedContent.trim();
    if (!content) {
      setEditError("Your message cannot be empty.");
      return;
    }

    setIsSavingEdit(true);
    setEditError("");
    try {
      const savedContent = await onEditMessage(message.id, content);
      setEditedContent(savedContent);
      setIsEditing(false);
    } catch (error) {
      setEditError(error.message);
    } finally {
      setIsSavingEdit(false);
    }
  }

  async function handleCopy() {
    try {
      await copyToClipboard(stripMarkdown(message.content));
      showCopyStatus("Copied!");
    } catch {
      showCopyStatus("Copy failed");
    }
  }

  function handleReplyWith() {
    copyToClipboard(stripMarkdown(message.content)).catch(() => {
      // Ignore clipboard errors for reply-with
    });
    if (onReplyWith) {
      onReplyWith(message);
    }
  }

  function handleSetRating(value) {
    setRating(value);
  }

  return (
    <div className={`message-row ${isAssistant ? "assistant-row" : "user-row"}`}>
      {/* Header line: avatar icon + label on the same row */}
      <div className="message-header">
        <div
          className={`avatar ${isAssistant ? "assistant-avatar" : "user-avatar"}`}
        >
          {isAssistant ? <Bot size={20} /> : <User size={20} />}
        </div>
        <div className="message-meta">
          <span className="message-label">{isAssistant ? "Assistant" : "You"}</span>
          {streaming && (
            <span
              className="streaming-indicator"
              role="status"
              aria-label="Assistant is thinking"
            >
              <span className="streaming-label">is thinking</span>
              <span className="thinking-dots" aria-hidden="true">
                <span>.</span>
                <span>.</span>
                <span>.</span>
              </span>
            </span>
          )}
          {isAssistant && latency && (
            <span
              className="latency-badge"
              title={
                latency.tokens_estimated
                  ? "Token counts are estimates."
                  : "Token counts reported by the model."
              }
            >
              {formatLatency(latency.total_ms)}
              {latency.total_ms != null && latency.input_tokens != null && " | "}
              {latency.input_tokens != null && (
                <>
                  {latency.tokens_estimated ? "~" : ""}
                  {latency.input_tokens} in / {latency.output_tokens} out tokens
                </>
              )}
            </span>
          )}
          {isRepliedTo && (
            <span className="reply-to-indicator" title="Has reply">
              <Reply size={12} />
            </span>
          )}
          {isAssistant && !streaming && (
            <div className="message-actions">
              <button
                className={`icon-button copy-button ${copyStatus === "Copied!" ? "copied" : ""}`}
                onClick={handleCopy}
                title={copyStatus || "Copy to clipboard"}
                aria-label={copyStatus || "Copy to clipboard"}
              >
                {copyStatus === "Copied!" ? <Check size={14} /> : <Copy size={14} />}
                {copyStatus && (
                  <span
                    className={`copy-tooltip ${copyStatus === "Copy failed" ? "error" : ""}`}
                    role="status"
                  >
                    {copyStatus}
                  </span>
                )}
              </button>
              <button
                className="icon-button reply-button"
                onClick={handleReplyWith}
                title="Reply to this message"
                aria-label="Reply to this message"
              >
                <Reply size={14} />
              </button>
              <button
                className={`icon-button rate-button rating-up ${rating === "up" ? "rated" : ""}`}
                onClick={() => handleSetRating("up")}
                title="Helpful"
                aria-label="Mark as helpful"
              >
                <ThumbsUp size={14} fill={rating === "up" ? "var(--accent)" : "none"} />
              </button>
              <button
                className={`icon-button rate-button rating-down ${rating === "down" ? "rated" : ""}`}
                onClick={() => handleSetRating("down")}
                title="Not helpful"
                aria-label="Mark as not helpful"
              >
                <ThumbsDown size={14} fill={rating === "down" ? "var(--danger)" : "none"} />
              </button>
            </div>
          )}
          {!isAssistant && !streaming && canEdit && !isEditing && (
            <div className="message-actions user-message-actions">
              <button
                className="icon-button edit-button"
                onClick={startEditing}
                title="Edit your message"
                aria-label="Edit your message"
              >
                <Pencil size={14} />
              </button>
            </div>
          )}
        </div>
      </div>

      {(!streaming || (message.content && typeof message.content === "string")) && (
        <div className="message-bubble">
          {replyContext && (
            <div className="reply-context">
              <div className="reply-context-header">
                <Reply size={13} className="reply-context-icon" />
                <span className="reply-context-label">
                  Replying to{" "}
                  {replyContext.role === "assistant" ? "Assistant" : "You"}
                </span>
              </div>
              <div className="reply-context-preview">
                {replyPreview.slice(0, 240)}
                {replyPreview.length > 240 && "…"}
              </div>
            </div>
          )}
          {isEditing ? (
            <form className="message-edit-panel" onSubmit={saveEditedMessage}>
              <textarea
                autoFocus
                className="message-edit-input"
                onChange={(event) => setEditedContent(event.target.value)}
                value={editedContent}
                aria-label="Edit your message"
              />
              {editError && (
                <p className="message-edit-error" role="alert">
                  {editError}
                </p>
              )}
              <div className="message-edit-actions">
                <button
                  className="message-edit-cancel"
                  disabled={isSavingEdit}
                  onClick={cancelEditing}
                  type="button"
                >
                  Cancel
                </button>
                <button
                  className="message-edit-save"
                  disabled={isSavingEdit || !editedContent.trim()}
                  type="submit"
                >
                  <Save size={14} />
                  {isSavingEdit ? "Saving..." : "Save"}
                </button>
              </div>
            </form>
          ) : (
            <div className={`message-text ${isAssistant ? "assistant-answer" : ""}`}>
              {isAssistant
                ? renderAssistantAnswer(message.content || "")
                : (typeof message.content === "string"
                    ? message.content
                    : String(message.content || "")
                  ).split("\n").map(
                    (line, index) => (
                      <p key={index}>
                        {renderInlineText(line, `user-${index}`)}
                      </p>
                    )
                  )}
            </div>
          )}
          {isAssistant && sources && sources.length > 0 && (
            <div className="sources-panel">
              <button
                className="sources-header"
                onClick={() => setSourcesExpanded((prev) => !prev)}
              >
                <div className="sources-title">
                  <FileText size={16} />
                  <span>Sources</span>
                  <span className="source-count">
                    {uniqueSources.length}
                  </span>
                </div>
                {sourcesExpanded ? (
                  <ChevronDown size={16} />
                ) : (
                  <ChevronRight size={16} />
                )}
              </button>

              {sourcesExpanded && (
                <div className="sources-list">
                  {uniqueSources.map((source, index) => (
                    <div
                      className="source-card"
                      key={index}
                    >
                      <div className="source-file-icon">
                        <FileText size={17} />
                      </div>

                      <div className="source-details">
                        <div className="source-details-header">
                          <strong>{typeof source.name === "string" ? source.name : String(source.name || "")}</strong>
                          <button
                            className="icon-button copy-source-button"
                            onClick={(event) => {
                              event.stopPropagation();
                              copyToClipboard(typeof source.content === "string" ? source.content : String(source.content || "")).catch(() => {
                                // Ignore clipboard errors for source copy
                              });
                            }}
                            title="Copy source content"
                            aria-label="Copy source content"
                          >
                            <Copy size={14} />
                          </button>
                        </div>
                        <span>{typeof source.description === "string" ? source.description : String(source.description || "")}</span>
                        <p>{typeof source.content === "string" ? source.content : String(source.content || "")}</p>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default Message;
