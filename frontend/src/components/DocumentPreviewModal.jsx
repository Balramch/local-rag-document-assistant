import { FileText, File, X, Loader } from "lucide-react";
import PDFViewer from "./PDFViewer";

const TEXT_EXTENSIONS = [".txt", ".md"];

/**
 * DocumentPreviewModal — full-screen document preview modal.
 *
 * Supports:
 *   - PDF files: rendered with react-pdf (page navigation, zoom, thumbnails, download)
 *   - Text files (TXT/MD): paginated text preview with page labels
 */
export function DocumentPreviewModal({
  document,
  preview,
  loading,
  error,
  onClose,
}) {
  if (!document || !document.document_id) {
    return null;
  }

  const fileName = preview?.source || document?.source || "Document";
  const extension = fileName.toLowerCase().endsWith(".pdf")
    ? ".pdf"
    : fileName.toLowerCase().endsWith(".txt")
      ? ".txt"
      : fileName.toLowerCase().endsWith(".md")
        ? ".md"
        : "";

  const fileType = (preview?.file_type || document?.file_type || "")
    .replace(".", "")
    .toUpperCase();

  // Construct the file-serving URL for PDFs (and other binary files).
  // The backend serves files at /api/documents/{document_id}/file.
  const configuredApiBase =
    import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8001";
  const apiBase = configuredApiBase
    .replace(/\/+$/, "")
    .replace(/\/api$/, "");
  const fileUrl = `${apiBase}/api/documents/${document.document_id}/file`;

  const isPdf = extension === ".pdf";
  const isText = TEXT_EXTENSIONS.includes(extension);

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
          {isPdf ? (
            <File size={20} className="document-preview-icon--pdf" />
          ) : (
            <FileText size={20} />
          )}
          <div className="document-preview-title">
            <span id="document-preview-title">{fileName}</span>
            {fileType && <small>{fileType} preview</small>}
          </div>
        </div>

        <div className="panel-content document-preview-content">
          {/* PDF viewer */}
          {isPdf && (
            <PDFViewer
              fileUrl={fileUrl}
              filename={fileName}
              onClose={onClose}
            />
          )}

          {/* Text preview */}
          {!isPdf && (
            <>
              {loading && (
                <p className="document-preview-status" role="status">
                  <Loader size={16} className="spin" />
                  Loading document preview…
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
                    <pre className="document-preview-text">{page.content}</pre>
                  </article>
                ))}
                {preview?.truncated && (
                  <p className="document-preview-truncated" role="status">
                    Preview is limited to the first 100,000 characters.
                  </p>
                )}
              </>
          )}
        </div>
      </section>
    </>
  );
}

export default DocumentPreviewModal;
