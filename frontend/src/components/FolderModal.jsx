import { useState } from "react";
import { Folder, LoaderCircle, Plus, X } from "lucide-react";

export function FolderModal({
  isOpen,
  onClose,
  onFolderCreate,
  onUploadToFolder,
  folders,
  fileName,
  loading,
  uploadProgress = 0,
  uploadStage = "",
}) {
  const [folderName, setFolderName] = useState("");
  const [selectedFolderIdState, setSelectedFolderId] = useState(
    folders[0]?.folder_id ?? null
  );
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const busy = loading || submitting;
  const selectedFolderId = folders.some(
    (folder) => folder.folder_id === selectedFolderIdState
  )
    ? selectedFolderIdState
    : folders[0]?.folder_id ?? null;

  if (!isOpen) return null;

  const handleSubmit = async (event) => {
    event.preventDefault();
    const trimmedName = folderName.trim();
    if (!trimmedName) {
      setError("Folder name is required.");
      return;
    }
    const duplicateName = folders.some(
      (folder) =>
        folder.folder_name.trim().toLowerCase() === trimmedName.toLowerCase()
    );
    if (duplicateName) {
      setError("A folder with this name already exists.");
      return;
    }

    setError("");
    setSubmitting(true);
    try {
      await onFolderCreate(trimmedName);
      setFolderName("");
      onClose();
    } catch (err) {
      setError(err.message || "Failed to create folder.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleUploadToFolder = async () => {
    if (!selectedFolderId) {
      setError("Please select a folder.");
      return;
    }
    setError("");
    setSubmitting(true);
    try {
      await onUploadToFolder(selectedFolderId);
      onClose();
    } catch (err) {
      setError(err.message || "Failed to upload document.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <div
        className="panel-backdrop"
        onClick={() => {
          if (!busy) onClose();
        }}
      />
      <div className="panel-fullscreen folder-modal-wrapper">
        <button
          type="button"
          className="panel-close"
          onClick={onClose}
          aria-label="Close upload"
          disabled={busy}
        >
          <X size={20} />
        </button>
        <div className="panel-header">
          <Folder size={20} />
          <span>Upload Document</span>
        </div>
        <div className="panel-content">
          <div className="folder-create-form">
            {fileName && (
              <p className="folder-upload-file" title={fileName}>
                File: {fileName}
              </p>
            )}
            {busy && uploadStage && (
              <div className="folder-upload-progress" role="status" aria-live="polite">
                <div
                  className="folder-upload-progress-track"
                  role="progressbar"
                  aria-label="Document upload and indexing progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={uploadProgress > 0 ? uploadProgress : undefined}
                  aria-valuetext={
                    uploadProgress > 0
                      ? `${uploadProgress}%`
                      : uploadStage
                  }
                >
                  <div
                    className={`folder-upload-progress-bar ${
                      uploadProgress > 0 ? "" : "is-indeterminate"
                    }`}
                    style={
                      uploadProgress > 0
                        ? { width: `${uploadProgress}%` }
                        : undefined
                    }
                  />
                </div>
                <strong>{uploadStage}</strong>
                <small>
                  Large documents can take longer. Keep this window open; success
                  will appear when indexing finishes.
                </small>
              </div>
            )}
            {folders.length > 0 && (
              <>
                <div className="form-group">
                  <label className="form-label" htmlFor="upload-folder-select">
                    Choose an existing folder
                  </label>
                  <select
                    id="upload-folder-select"
                    className="form-input"
                    value={selectedFolderId}
                    onChange={(event) => setSelectedFolderId(event.target.value)}
                    disabled={busy}
                  >
                    {folders.map((folder) => (
                      <option key={folder.folder_id} value={folder.folder_id}>
                        {folder.folder_name}
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  type="button"
                  className="icon-button primary-button folder-existing-upload-button"
                  onClick={handleUploadToFolder}
                  disabled={busy || !selectedFolderId}
                >
                  {busy ? (
                    <>
                      <LoaderCircle size={16} className="spin" />
                      <span>Uploading and indexing...</span>
                    </>
                  ) : (
                    "Upload to Selected Folder"
                  )}
                </button>
                <div className="folder-upload-divider">
                  <span>OR CREATE A NEW FOLDER</span>
                </div>
              </>
            )}
            <form className="folder-create-form" onSubmit={handleSubmit}>
              <div className="form-group">
                <label className="form-label" htmlFor="new-upload-folder-name">
                  {folders.length > 0
                    ? "New folder name"
                    : "Create a folder for this upload"}
                </label>
                <input
                  id="new-upload-folder-name"
                  type="text"
                  className="form-input"
                  value={folderName}
                  onChange={(event) => setFolderName(event.target.value)}
                  placeholder="e.g., Project Documents"
                  autoFocus={folders.length === 0}
                  disabled={busy}
                />
              </div>
              {error && <div className="form-error">{error}</div>}
              <div className="form-actions">
                <button
                  type="button"
                  className="icon-button secondary-button"
                  onClick={onClose}
                  disabled={busy}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="icon-button primary-button"
                  disabled={busy || !folderName.trim()}
                >
                  {busy ? (
                    <>
                      <LoaderCircle size={16} className="spin" />
                      Uploading and indexing...
                    </>
                  ) : (
                    <>
                      <Plus size={16} />
                      Create Folder & Upload
                    </>
                  )}
                </button>
              </div>
            </form>
          </div>
        </div>
      </div>
    </>
  );
}

export default FolderModal;
