import { useState } from "react";

import {
  Bot,
  Plus,
  MessageSquare,
  FileText,
  ChevronDown,
  ChevronRight,
  User,
  Trash2,
  Database,
  Search,
  Eye,
  X,
  Settings,
  Folder,
  Pencil,
  Users,
  LogOut,
} from "lucide-react";

export function Sidebar({
  chats,
  activeChat,
  onNewChat,
  onSelectChat,
  onClose,
  visibleSources,
  documentsLoading,
  documentsError,
  onDeleteDocument,
  onPreviewDocument,
  deletingDocumentId,
  onDeleteChat,
  deletingChatId,
  folders,
  selectedFolderId,
  onFolderChange,
  onRenameFolder,
  onDeleteFolder,
  folderActionBusy,
  userPage,
  onOpenUserPage,
  currentUser,
  onLogout,
}) {
  const [knowledgeBaseOpen, setKnowledgeBaseOpen] = useState(true);
  const [chatSearch, setChatSearch] = useState("");
  const selectedFolder = folders.find(
    (folder) => String(folder.folder_id) === String(selectedFolderId)
  );
  const knowledgeBaseScope = selectedFolder?.folder_name ?? "All Documents";
  const normalizedChatSearch = chatSearch.trim().toLowerCase();
  const filteredChats = chats.filter((chat) =>
    String(chat.title || "").toLowerCase().includes(normalizedChatSearch)
  );

  function closeMobileNavigation() {
    if (window.matchMedia("(max-width: 700px)").matches) {
      onClose();
    }
  }

  return (
    <aside className="sidebar">
      {/* Sidebar Header */}
      <div className="sidebar-top">
        <div className="brand">
          <div className="brand-icon">
            <Bot size={23} />
          </div>
          <div>
            <h2>Local RAG</h2>
            <span>Document Assistant</span>
          </div>
        </div>
        <button
          className="icon-button sidebar-close"
          onClick={onClose}
          aria-label="Close sidebar"
        >
          <X size={19} />
        </button>
      </div>

      {/* New Chat */}
      <button
        className="new-chat-button"
        onClick={() => {
          onNewChat();
          closeMobileNavigation();
        }}
      >
        <Plus size={18} />
        <span>New chat</span>
      </button>

      {/* Workspace Navigation */}
      <div className="sidebar-section workspace-section">
        <div className="section-label">WORKSPACE</div>

        {/* Folder Selector */}
        {folders.length > 0 && (
          <div className="folder-selector">
            <label className="folder-label">
              <Folder size={14} />
              <span>Folder</span>
            </label>
            <select
              className="folder-select"
              value={selectedFolderId ?? ""}
              onChange={(event) => {
                const val = event.target.value;
                onFolderChange(val === "" ? null : val);
                closeMobileNavigation();
              }}
            >
              <option value="">All Documents</option>
              {folders.map((folder) => (
                <option key={folder.folder_id} value={folder.folder_id}>
                  {folder.folder_name}
                </option>
              ))}
            </select>
            {selectedFolderId && (
              <div className="folder-actions">
                <button
                  type="button"
                  className="folder-action-button"
                  onClick={() => onRenameFolder(selectedFolderId)}
                  disabled={folderActionBusy}
                >
                  <Pencil size={14} />
                  <span>Rename</span>
                </button>
                <button
                  type="button"
                  className="folder-action-button folder-delete-button"
                  onClick={() => onDeleteFolder(selectedFolderId)}
                  disabled={folderActionBusy}
                >
                  <Trash2 size={14} />
                  <span>Delete</span>
                </button>
              </div>
            )}
          </div>
        )}

        {/* Knowledge Base Toggle */}
        <button
          className="nav-item knowledge-base-toggle"
          onClick={() => setKnowledgeBaseOpen((previous) => !previous)}
          aria-expanded={knowledgeBaseOpen}
        >
          <Database size={17} />
          <span>Knowledge base</span>
          <span
            className="knowledge-base-count"
            title={`${visibleSources.length} documents in ${knowledgeBaseScope}`}
            aria-label={`${visibleSources.length} documents in ${knowledgeBaseScope}`}
          >
            {visibleSources.length}
          </span>
          {knowledgeBaseOpen ? (
            <ChevronDown size={16} />
          ) : (
            <ChevronRight size={16} />
          )}
        </button>

        {/* Expandable Document List */}
        {knowledgeBaseOpen && (
          <div className="sidebar-documents">
            <div className="sidebar-documents-heading">
              <span title={`${knowledgeBaseScope} documents`}>
                {selectedFolder
                  ? `${selectedFolder.folder_name} documents`
                  : "DOCUMENTS"}
              </span>
            </div>

            <div className="sidebar-document-list">
              {documentsLoading && (
                <>
                  <div className="skeleton-document">
                    <div className="skeleton-avatar" />
                    <div className="skeleton-content">
                      <div className="skeleton-text short skeleton-line" />
                      <div className="skeleton-text medium skeleton-line" />
                    </div>
                  </div>
                  <div className="skeleton-document">
                    <div className="skeleton-avatar" />
                    <div className="skeleton-content">
                      <div className="skeleton-text medium skeleton-line" />
                      <div className="skeleton-text short skeleton-line" />
                    </div>
                  </div>
                  <div className="skeleton-document">
                    <div className="skeleton-avatar" />
                    <div className="skeleton-content">
                      <div className="skeleton-text long skeleton-line" />
                      <div className="skeleton-text short skeleton-line" />
                    </div>
                  </div>
                </>
              )}

              {!documentsLoading && documentsError && (
                <p className="sidebar-document-error">{documentsError}</p>
              )}

              {!documentsLoading &&
                !documentsError &&
                visibleSources.length === 0 && (
                  <p className="sidebar-document-status">
                    {selectedFolderId
                      ? "No documents in this folder."
                      : "No documents indexed yet."}
                  </p>
                )}

              {!documentsLoading &&
                !documentsError &&
                visibleSources.map((document) => {
                  const isDeleting =
                    deletingDocumentId === document.document_id;

                  return (
                    <div
                      className="sidebar-document-item"
                      key={document.document_id}
                    >
                      <div className="sidebar-document-info">
                        <div className="sidebar-document-icon">
                          <FileText size={15} />
                        </div>
                        <div className="sidebar-document-details">
                          <span
                            className="sidebar-document-name"
                            title={document.source}
                          >
                            {document.source}
                          </span>
                          <small>
                            {document.chunks} chunks · {document.origin}
                          </small>
                        </div>
                      </div>

                      <div className="sidebar-document-actions">
                        <button
                          type="button"
                          className="sidebar-document-preview"
                          title={`Preview ${document.source}`}
                          aria-label={`Preview ${document.source}`}
                          onClick={() => onPreviewDocument(document)}
                        >
                          <Eye size={15} />
                        </button>
                        <button
                          type="button"
                          className="sidebar-document-delete"
                          title={`Delete ${document.source}`}
                          aria-label={`Delete ${document.source}`}
                          disabled={Boolean(deletingDocumentId)}
                          onClick={() => onDeleteDocument(document)}
                        >
                          {isDeleting ? (
                            <span className="delete-loading">...</span>
                          ) : (
                            <Trash2 size={15} />
                          )}
                        </button>
                      </div>
                    </div>
                  );
                })}
            </div>
          </div>
        )}
      </div>

      {/* Recent Chats */}
      <div className="sidebar-section history-section">
        <div className="section-heading">
          <span className="section-label">RECENT CHATS</span>
        </div>

        <div className="chat-search">
          <Search size={15} aria-hidden="true" />
          <input
            type="search"
            value={chatSearch}
            onChange={(event) => setChatSearch(event.target.value)}
            placeholder="Search chats"
            aria-label="Search chats"
          />
          {chatSearch && (
            <button
              type="button"
              onClick={() => setChatSearch("")}
              aria-label="Clear chat search"
            >
              <X size={14} />
            </button>
          )}
        </div>

        <div className="history-list">
          {filteredChats.map((chat) => {
            const isDeleting = deletingChatId === chat.id;

            return (
              <div key={chat.id} className="history-item-wrapper">
                <button
                  className={`history-item ${
                    activeChat === chat.id ? "selected" : ""
                  }`}
                  onClick={() => {
                    onSelectChat(chat.id);
                    closeMobileNavigation();
                  }}
                  title={chat.title}
                >
                  <MessageSquare size={15} />
                  <span>{chat.title}</span>
                </button>

                {/* Delete Chat */}
                <button
                  type="button"
                  className="history-item-delete"
                  title={`Delete ${chat.title}`}
                  aria-label={`Delete ${chat.title}`}
                  disabled={Boolean(deletingChatId)}
                  onClick={(event) => {
                    event.stopPropagation();
                    onDeleteChat(chat);
                  }}
                >
                  {isDeleting ? (
                    <span className="delete-loading">...</span>
                  ) : (
                    <Trash2 size={13} />
                  )}
                </button>
              </div>
            );
          })}
          {filteredChats.length === 0 && (
            <p className="chat-search-empty">
              {normalizedChatSearch
                ? "No chats match your search."
                : "No chats yet."}
            </p>
          )}
        </div>
      </div>

      {/* Sidebar Footer */}
      <div className="sidebar-bottom">
        <div className="section-label">USER</div>
        <button
          type="button"
          className={`profile-button ${userPage === "profile" ? "active" : ""}`}
          onClick={() => {
            onOpenUserPage("profile");
            closeMobileNavigation();
          }}
          aria-current={userPage === "profile" ? "page" : undefined}
        >
          <div className="avatar small-avatar">
            <User size={17} />
          </div>
          <div className="profile-info">
            <strong>{currentUser.name}</strong>
          </div>
        </button>
        {currentUser.role === "admin" && (
          <button
            type="button"
            className={`profile-settings-button ${
              userPage === "users" ? "active" : ""
            }`}
            onClick={() => {
              onOpenUserPage("users");
              closeMobileNavigation();
            }}
            aria-current={userPage === "users" ? "page" : undefined}
          >
            <Users size={16} />
            <span>Manage users</span>
          </button>
        )}
        <button
          type="button"
          className={`profile-settings-button ${
            userPage === "settings" ? "active" : ""
          }`}
          onClick={() => {
            onOpenUserPage("settings");
            closeMobileNavigation();
          }}
          aria-current={userPage === "settings" ? "page" : undefined}
        >
          <Settings size={16} />
          <span>Settings</span>
        </button>
        <button
          type="button"
          className="profile-settings-button sidebar-logout-button"
          onClick={onLogout}
        >
          <LogOut size={16} />
          <span>Sign out</span>
        </button>
      </div>
    </aside>
  );
}

export default Sidebar;
