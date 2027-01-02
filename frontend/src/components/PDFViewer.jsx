import { useState, useEffect, useRef } from "react";
import {
  Document,
  Page,
  pdfjs,
} from "react-pdf";

/**
 * PDFViewer — renders a PDF file using pdf.js (react-pdf).
 *
 * Props:
 *   fileUrl   — URL to the PDF file (served by /api/documents/{id}/file)
 *   filename  — original filename for the download button
 *   onClose   — called when the user closes the viewer
 *
 * Features:
 *   - Page-by-page rendering with navigation
 *   - Zoom in/out (50% – 400%)
 *   - Page thumbnail strip
 *   - Download original file
 *   - Fullscreen toggle
 *   - Fetches PDF with auth headers so protected endpoints work.
 */

const AUTH_TOKEN_KEY = "local-rag-auth-token";

function getAuthHeaders() {
  const token = sessionStorage.getItem(AUTH_TOKEN_KEY);
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export default function PDFViewer({ fileUrl, filename, onClose }) {
  const [blobUrl, setBlobUrl] = useState(null);
  const [numPages, setNumPages] = useState(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [zoom, setZoom] = useState(1.0);
  const [fullscreen, setFullscreen] = useState(false);
  const [fetchLoading, setFetchLoading] = useState(true);
  const [fetchError, setFetchError] = useState(null);
  const [renderLoading, setRenderLoading] = useState(false);
  const [renderError, setRenderError] = useState(null);

  // Load the pdf.js worker from CDN so we don't have to bundle it.
  // Use https:// directly to avoid the http→https redirect that breaks CORS.
  useEffect(() => {
    pdfjs.GlobalWorkerOptions.workerSrc = `https://unpkg.com/pdfjs-dist@${pdfjs.version}/build/pdf.worker.min.mjs`;
  }, []);

  // Fetch the PDF with auth headers and create a blob URL for react-pdf.
  useEffect(() => {
    let cancelled = false;

    async function fetchPdf() {
      try {
        setFetchLoading(true);
        setFetchError(null);

        const response = await fetch(fileUrl, {
          headers: getAuthHeaders(),
        });

        if (!response.ok) {
          throw new Error(`Failed to load PDF: HTTP ${response.status}`);
        }

        const blob = await response.blob();
        const url = URL.createObjectURL(blob);

        if (!cancelled) {
          setBlobUrl(url);
          setFetchLoading(false);
        }
      } catch (error) {
        if (!cancelled) {
          setFetchError(error.message || "Failed to load PDF.");
          setFetchLoading(false);
        }
      }
    }

    fetchPdf();

    return () => {
      cancelled = true;
      if (blobUrl) {
        URL.revokeObjectURL(blobUrl);
      }
    };
  }, [fileUrl]);

  const onDocumentLoadSuccess = ({ numPages: totalPages }) => {
    setNumPages(totalPages);
    setRenderLoading(false);
  };

  const onDocumentLoadError = (err) => {
    setRenderError("Failed to render PDF. Please try downloading the file instead.");
    setRenderLoading(false);
    console.error("PDF render error:", err);
  };

  const zoomLevels = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0];
  const zoomIndex = zoomLevels.indexOf(zoom);
  const canZoomOut = zoomIndex > 0;
  const canZoomIn = zoomIndex < zoomLevels.length - 1;

  const handleDownload = () => {
    const link = document.createElement("a");
    link.href = fileUrl;
    link.download = filename || "document.pdf";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const isLoading = fetchLoading || renderLoading;

  if (fetchError) {
    return (
      <div
        className="pdf-viewer pdf-viewer--error"
        style={{ height: "100%", width: "100%" }}
      >
        <div className="pdf-viewer__error">
          <p>{fetchError}</p>
          <button
            type="button"
            className="pdf-viewer__download"
            onClick={handleDownload}
          >
            Download {filename || "PDF"}
          </button>
          <button
            type="button"
            className="pdf-viewer__close"
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>
    );
  }

  if (renderError) {
    return (
      <div
        className="pdf-viewer pdf-viewer--error"
        style={{ height: "100%", width: "100%" }}
      >
        <div className="pdf-viewer__error">
          <p>{renderError}</p>
          <button
            type="button"
            className="pdf-viewer__download"
            onClick={handleDownload}
          >
            Download {filename || "PDF"}
          </button>
          <button
            type="button"
            className="pdf-viewer__close"
            onClick={onClose}
          >
            Close
          </button>
        </div>
      </div>
    );
  }

  return (
    <div
      className={`pdf-viewer ${fullscreen ? "pdf-viewer--fullscreen" : ""}`}
      style={{ height: "100%", width: "100%", position: "relative" }}
    >
      {/* Header / controls */}
      <header className="pdf-viewer__header">
        <div className="pdf-viewer__title">
          {filename || "Document"}
        </div>

        <div className="pdf-viewer__controls">
          <button
            type="button"
            className="pdf-viewer__btn"
            onClick={handleDownload}
            title="Download PDF"
            disabled={!blobUrl}
          >
            ⬇️
          </button>

          <button
            type="button"
            className="pdf-viewer__btn"
            onClick={() => setZoom(zoomLevels[Math.max(0, zoomIndex - 1)])}
            disabled={!canZoomOut || isLoading}
            title="Zoom out"
          >
            −
          </button>
          <span className="pdf-viewer__zoom">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            className="pdf-viewer__btn"
            onClick={() => setZoom(zoomLevels[Math.min(zoomLevels.length - 1, zoomIndex + 1)])}
            disabled={!canZoomIn || isLoading}
            title="Zoom in"
          >
            +
          </button>

          <button
            type="button"
            className="pdf-viewer__btn pdf-viewer__btn--fullscreen"
            onClick={() => setFullscreen((prev) => !prev)}
            disabled={isLoading}
            title={fullscreen ? "Exit fullscreen" : "Fullscreen"}
          >
            {fullscreen ? "⛶" : "⤢"}
          </button>

          <button
            type="button"
            className="pdf-viewer__btn pdf-viewer__btn--close"
            onClick={onClose}
            title="Close"
          >
            ✕
          </button>
        </div>
      </header>

      {/* Main viewer area */}
      <div className="pdf-viewer__body">
        {/* Thumbnail strip */}
        {numPages && numPages > 1 && (
          <div className="pdf-viewer__thumbnails">
            <span className="pdf-viewer__thumb-label">Pages</span>
            <div className="pdf-viewer__thumb-list">
              {Array.from({ length: numPages }, (_, i) => i + 1).map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`pdf-viewer__thumb ${pageNumber === p ? "pdf-viewer__thumb--active" : ""}`}
                  onClick={() => setPageNumber(p)}
                  title={`Page ${p}`}
                >
                  {p}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* PDF rendering area */}
        <div className="pdf-viewer__canvas-wrapper">
          {isLoading ? (
            <div className="pdf-viewer__loading">Loading PDF…</div>
          ) : blobUrl ? (
            <div className="pdf-viewer__canvas" style={{ transform: `scale(${zoom})`, transformOrigin: 'top left' }}>
              <Document
                file={blobUrl}
                loading={false}
                onLoadSuccess={onDocumentLoadSuccess}
                onLoadError={onDocumentLoadError}
              >
                <Page
                  pageNumber={pageNumber}
                  className="pdf-viewer__page"
                  renderTextLayer={true}
                  renderAnnotationLayer={true}
                />
              </Document>
            </div>
          ) : null}

          {/* Page navigation */}
          <div className="pdf-viewer__nav">
            <button
              type="button"
              className="pdf-viewer__nav-btn"
              onClick={() => setPageNumber((p) => Math.max(1, p - 1))}
              disabled={pageNumber <= 1 || isLoading}
              title="Previous page"
            >
              ‹
            </button>
            <span className="pdf-viewer__page-info">
              {pageNumber} / {numPages || "?"}
            </span>
            <button
              type="button"
              className="pdf-viewer__nav-btn"
              onClick={() => setPageNumber((p) => Math.min(numPages || p, p + 1))}
              disabled={!numPages || pageNumber >= numPages || isLoading}
              title="Next page"
            >
              ›
            </button>

            <label className="pdf-viewer__page-jump">
              Go to page
              <input
                type="number"
                min={1}
                max={numPages || 1}
                value={pageNumber}
                onChange={(e) => {
                  const v = parseInt(e.target.value, 10);
                  if (!isNaN(v) && v >= 1 && v <= (numPages || 1)) {
                    setPageNumber(v);
                  }
                }}
                className="pdf-viewer__page-input"
              />
            </label>
          </div>
        </div>
      </div>
    </div>
  );
}
