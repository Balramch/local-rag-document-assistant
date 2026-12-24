
import { useState, useRef, forwardRef, useImperativeHandle } from "react";

import {
  FileText,
  FileUp,
  X,
  AlertCircle,
  CheckCircle,
  Loader,
} from "lucide-react";

const MAX_FILE_SIZE = 20 * 1024 * 1024;

const ALLOWED_EXTENSIONS = [
  ".pdf",
  ".txt",
  ".docx",
  ".md",
];

const DocumentUpload = forwardRef(({
  selectedFile,
  onFileChange,
  uploadMode,
  onUploadModeChange,
  onUpload,
  isUploading,
  uploadMessage,
}, ref) => {
  const [isDragging, setIsDragging] = useState(false);
  const [fileError, setFileError] = useState("");
  const fileInputRef = useRef(null);

  useImperativeHandle(ref, () => ({
    open: () => {
      fileInputRef.current?.click();
    },
  }));

  function validateFile(file) {
    if (!file) return false;

    const extension = `.${file.name.split(".").pop().toLowerCase()}`;

    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      setFileError(
        "Unsupported format. Please select PDF, TXT, DOCX, or MD."
      );
      return false;
    }

    if (file.size > MAX_FILE_SIZE) {
      setFileError("File size must not exceed 20 MB.");
      return false;
    }

    if (file.size === 0) {
      setFileError("The selected file is empty.");
      return false;
    }

    setFileError("");
    onFileChange(file);
    return true;
  }

  function handleFileInput(event) {
    const file = event.target.files?.[0];
    validateFile(file);
    event.target.value = "";
  }

  function handleDrop(event) {
    event.preventDefault();
    setIsDragging(false);

    const file = event.dataTransfer.files?.[0];
    validateFile(file);
  }

  function handleRemoveFile() {
    onFileChange(null);
    setFileError("");
  }

  function formatFileSize(bytes) {
    if (bytes < 1024 * 1024) {
      return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  return (
    <div className="document-upload">
      <input
        ref={fileInputRef}
        id="document-upload-input"
        className="file-input-hidden"
        type="file"
        accept=".pdf,.txt,.docx,.md"
        onChange={handleFileInput}
        disabled={isUploading}
      />

      <div
        className={`upload-dropzone ${
          isDragging ? "dragging" : ""
        }`}
        onClick={() => {
          if (!isUploading && !selectedFile) {
            fileInputRef.current?.click();
          }
        }}
        onKeyDown={(event) => {
          if (
            !isUploading &&
            !selectedFile &&
            (event.key === "Enter" || event.key === " ")
          ) {
            event.preventDefault();
            fileInputRef.current?.click();
          }
        }}
        role="button"
        tabIndex={isUploading || selectedFile ? -1 : 0}
        aria-label="Select or drop a document"
        onDragOver={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        {!selectedFile ? (
          <div className="upload-empty">
            <FileUp size={22} />

            <div>
              <strong>Drop a document here</strong>
              <span>or click here to browse files</span>
            </div>

            <small>
              PDF, TXT, DOCX, MD · Maximum 20 MB
            </small>
          </div>
        ) : (
          <div className="selected-file">
            <div className="selected-file-icon">
              <FileText size={19} />
            </div>

            <div className="selected-file-details">
              <strong>{selectedFile.name}</strong>
              <span>{formatFileSize(selectedFile.size)}</span>
            </div>

            {!isUploading && (
              <button
                type="button"
                className="remove-file-button"
                onClick={(event) => {
                  event.stopPropagation();
                  handleRemoveFile();
                }}
                aria-label="Remove selected document"
                title="Remove document"
              >
                <X size={17} />
              </button>
            )}
          </div>
        )}
      </div>

      {fileError && (
        <div className="upload-error">
          <AlertCircle size={15} />
          <span>{fileError}</span>
        </div>
      )}

      {uploadMessage && (
        <div
          className={
            uploadMessage.startsWith("Upload failed")
              ? "upload-error"
              : "upload-success"
          }
        >
          {uploadMessage.startsWith("Upload failed") ? (
            <AlertCircle size={15} />
          ) : (
            <CheckCircle size={15} />
          )}

          <span>{uploadMessage}</span>
        </div>
      )}

      {selectedFile && (
        <>
          <div className="selected-file-actions">
            <p className="upload-mode-description">
              {uploadMode === "permanent"
                ? "This document will be saved and indexed in your persistent knowledge base."
                : "Temporary comparison is not available yet."}
            </p>

            <button
              type="button"
              className="upload-submit-button"
              onClick={onUpload}
              disabled={
                !selectedFile ||
                isUploading ||
                uploadMode !== "permanent"
              }
            >
              {isUploading ? (
                <>
                  <Loader size={16} className="spin" />
                  <span>Uploading and indexing...</span>
                </>
              ) : (
                <>
                  <FileUp size={16} />
                  <span>Add to knowledge base</span>
                </>
              )}
            </button>
          </div>
        </>
      )}
    </div>
  );
});

export default DocumentUpload;
