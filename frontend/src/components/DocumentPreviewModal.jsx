import { FileText, X } from "lucide-react";

export function DocumentPreviewModal({
  document,
  preview,
  loading,
  error,
  onClose,
}) {
  const fileType = (preview?.file_type || document.file_type || "")
    .replace(".", "")
    .toUpperCase();

  return (
    <>
      <div
        className="panel-backdrop document-preview-backdrop"
        onClick={onClose}
      />
      <section
        className="panel-fullscreen document-preview-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="document-preview-title"
      >
        <button
          type="button"
          className="panel-close"
          onClick={onClose}
          aria-label="Close document preview"
          autoFocus
        >
          <X size={20} />
        </button>
        <div className="panel-header document-preview-header">
          <FileText size={20} />
          <div className="document-preview-title">
            <span id="document-preview-title">
              {preview?.source || document.source}
            </span>
            {fileType && <small>{fileType} preview</small>}
          </div>
        </div>
        <div className="panel-content document-preview-content">
          {loading && (
            <p className="document-preview-status" role="status">
              Loading document preview...
            </p>
          )}
          {error && (
            <p className="document-preview-error" role="alert">
              {error}
            </p>
          )}
          {!loading &&
            !error &&
            preview?.pages.map((page, index) => (
              <article
                className="document-preview-page"
                key={`${page.page ?? "content"}-${index}`}
              >
                {page.page != null && (
                  <h3 className="document-preview-page-label">
                    Page {page.page}
                  </h3>
                )}
                <pre>{page.content}</pre>
              </article>
            ))}
          {preview?.truncated && (
            <p className="document-preview-truncated" role="status">
              Preview is limited to the first 100,000 characters.
            </p>
          )}
        </div>
      </section>
    </>
  );
}

export default DocumentPreviewModal;
