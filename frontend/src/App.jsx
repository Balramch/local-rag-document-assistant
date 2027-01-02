import { useEffect, useLayoutEffect, useRef, useState } from "react";

import {
  Bot,
  PanelLeftClose,
  PanelLeft,
  ChevronRight,
  Sparkles,
  Database,
  X,
  SlidersHorizontal,
  Download,
  FileUp,
  AlertCircle,
  CheckCircle,
} from "lucide-react";

import {
  fetchModels,
  fetchDocuments,
  fetchDocumentPreview,
  uploadDocument,
  deleteDocument as apiDeleteDocument,
  fetchSessions,
  fetchSessionMessages as apiFetchSessionMessages,
  updateSessionMessage as apiUpdateSessionMessage,
  deleteSession as apiDeleteSession,
  chatStream,
  fetchMetrics,
  fetchFolders,
  createFolder as apiCreateFolder,
  updateFolder as apiUpdateFolder,
  deleteFolder as apiDeleteFolder,
  fetchAuthSetupStatus,
  fetchCurrentUser,
  setupFirstAdmin,
  login,
  signup,
  logout,
  clearAuthToken,
  updateCurrentUser,
  fetchUploadStatus,
  fetchLLMConfig,
  fetchSemanticCacheStats,
  clearSemanticCache,
  runRetrievalEvaluation,
} from "./api";
import Sidebar from "./components/Sidebar";
import Message from "./components/Message";
import ConfigurationPanel from "./components/ConfigurationPanel";
import MetricsPanel from "./components/MetricsPanel";
import ChatComposer from "./components/ChatComposer";
import FolderModal from "./components/FolderModal";
import LLMConfigPanel from "./components/LLMConfigPanel";
import DocumentPreviewModal from "./components/DocumentPreviewModal";
import UserPages from "./components/UserPages";
import AuthScreen from "./components/AuthScreen";
import UserManagementPage from "./components/UserManagementPage";
import { findMentionedFolder } from "./folderMatching";
import "./App.css";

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

// --------------------------------------------------
// Main Application
// --------------------------------------------------

function App() {
  const [currentUser, setCurrentUser] = useState(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [setupRequired, setSetupRequired] = useState(false);
  const [authSubmitting, setAuthSubmitting] = useState(false);
  const [authError, setAuthError] = useState("");
  const [theme, setTheme] = useState(() => {
    const savedTheme = window.localStorage.getItem("local-rag-theme");
    return ["dark", "color", "light"].includes(savedTheme)
      ? savedTheme
      : "dark";
  });

  // Conversation State
  const [messages, setMessages] = useState([]);
  const [chats, setChats] = useState([]);
  const [activeChat, setActiveChat] = useState(null);
  const [sessionId, setSessionId] = useState(null);
  const hasAutoSelectedSession = useRef(false);
  const sessionLoadRequest = useRef(0);
  const chatViewVersion = useRef(0);
  const fileInputRef = useRef(null);
  const messagesContainerRef = useRef(null);
  const textareaRef = useRef(null);

  // Chat Input
  const [input, setInput] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [isLoadingChat, setIsLoadingChat] = useState(false);
  const [streamStatus, setStreamStatus] = useState("");
  const [apiError, setApiError] = useState("");
  const [chatLimitReached, setChatLimitReached] = useState(false);
  const [documentLanguage, setDocumentLanguage] = useState("auto");

  // Document Upload
  const [selectedFile, setSelectedFile] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadStage, setUploadStage] = useState("");

  // LLM Configuration
  const [llmConfig, setLLMConfig] = useState({
    configured: false,
    configs: [],
  });
  const [llmConfigLoading, setLLMConfigLoading] = useState(false);
  const [llmConfigOpen, setLlmConfigOpen] = useState(false);

  // Reply to message (WhatsApp-style)
  const [replyingTo, setReplyingTo] = useState(null);

  // Folder modal
  const [folderModalOpen, setFolderModalOpen] = useState(false);
  const [pendingFile, setPendingFile] = useState(null);

  // Sidebar and Settings
  const [sidebarOpen, setSidebarOpen] = useState(() =>
    window.matchMedia("(min-width: 701px)").matches
  );
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [metricsOpen, setMetricsOpen] = useState(false);
  const [exportMenuOpen, setExportMenuOpen] = useState(false);
  const exportMenuRef = useRef(null);
  const [userPage, setUserPage] = useState(null);

  // Document Deletion
  const [deletingDocumentId, setDeletingDocumentId] = useState(null);
  const [previewDocument, setPreviewDocument] = useState(null);
  const [documentPreview, setDocumentPreview] = useState(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState("");
  const previewRequestId = useRef(0);

  // Models
  const [selectedModel, setSelectedModel] = useState("");
  const [availableModels, setAvailableModels] = useState([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState("");

  // Documents
  const [availableSources, setAvailableSources] = useState([]);
  const [selectedSources, setSelectedSources] = useState([]);
  const [documentsLoading, setDocumentsLoading] = useState(true);
  const [documentsError, setDocumentsError] = useState("");
  const documentRefreshInterval = useRef(null);

  // Folders
  const [folders, setFolders] = useState([]);
  const [selectedFolderId, setSelectedFolderId] = useState(null);
  const [folderActionBusy, setFolderActionBusy] = useState(false);
  const visibleSources =
    selectedFolderId === null
      ? availableSources
      : availableSources.filter(
          (document) =>
            String(document.folder_id ?? "") === String(selectedFolderId)
        );

  // Upload message state — transient upload/delete feedback.
  const [uploadMessage, setUploadMessageState] = useState("");
  const notificationMessage = apiError || uploadMessage;
  const notificationIsError =
    Boolean(apiError) || uploadMessage.startsWith("Upload failed");

  // Metrics / Evaluation dashboard
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [metricsError, setMetricsError] = useState("");
  const [retrievalMetrics, setRetrievalMetrics] = useState({});
  const [ragasMetrics, setRagasMetrics] = useState({});
  const [metricsTotalQuestions, setMetricsTotalQuestions] = useState(0);
  const [metricsGeneratedAt, setMetricsGeneratedAt] = useState(null);

  // Retrieval Settings
  const [searchMode, setSearchMode] = useState("mmr");
  const [topK, setTopK] = useState(8);
  const [rerankingEnabled, setRerankingEnabled] = useState(true);
  const [agentMode, setAgentMode] = useState(false);
  const [useQueryExpansion, setUseQueryExpansion] = useState(true);

  // Generation Settings
  const [temperature, setTemperature] = useState(0);

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem("local-rag-theme", theme);
  }, [theme]);

  useLayoutEffect(() => {
    const messagesContainer = messagesContainerRef.current;
    if (messagesContainer) {
      messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }
  }, [messages]);

  useEffect(() => {
    if (!exportMenuOpen) return undefined;

    function handlePointerDown(event) {
      if (!exportMenuRef.current?.contains(event.target)) {
        setExportMenuOpen(false);
      }
    }

    function handleKeyDown(event) {
      if (event.key === "Escape") {
        setExportMenuOpen(false);
      }
    }

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [exportMenuOpen]);

  // ------------------------------------------------
  // Fetch Indexed Documents
  // ------------------------------------------------

  async function refreshDocuments(newDocumentId = null) {
    // When a specific document was just uploaded, ChromaDB may need a moment
    // to make it visible to list_documents(). Retry briefly so the sidebar
    // shows the document immediately instead of requiring a manual refresh.
    const maxAttempts = newDocumentId ? 4 : 1;
    const retryDelayMs = 800;

    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      try {
        setDocumentsLoading(true);
        setDocumentsError("");

        const data = await fetchDocuments();

        if (!Array.isArray(data.documents)) {
          throw new Error("Invalid document response.");
        }

        const documents = data.documents;
        setAvailableSources(documents);

        // Reset selectedFolderId if it no longer matches any document's folder.
        // This prevents orphaned folder references from hiding all documents.
        if (
          selectedFolderId !== null &&
          !documents.some(
            (document) => String(document.folder_id ?? "") === String(selectedFolderId)
          )
        ) {
          setSelectedFolderId(null);
        }

        setSelectedSources((previous) => {
          // Select all documents on initial load.
          if (previous.length === 0 && !newDocumentId) {
            return documents.map((document) => document.document_id);
          }

          // Remove deleted documents from selection.
          const validIds = new Set(
            documents.map((document) => document.document_id)
          );

          const updated = previous.filter((id) => validIds.has(id));

          // Automatically select a newly uploaded document.
          if (
            newDocumentId &&
            validIds.has(newDocumentId) &&
            !updated.includes(newDocumentId)
          ) {
            updated.push(newDocumentId);
          }

          return updated;
        });

        // If we expected a newly uploaded document but it isn't visible yet,
        // retry after a short delay instead of returning an empty list.
        if (
          newDocumentId &&
          !documents.some((document) => document.document_id === newDocumentId) &&
          attempt < maxAttempts - 1
        ) {
          await new Promise((resolve) => setTimeout(resolve, retryDelayMs));
          continue;
        }

        return true;
      } catch (error) {
        setDocumentsError(error.message);
        setAvailableSources([]);

        // Do not clear existing selection on a failed refresh.
        return false;
      } finally {
        setDocumentsLoading(false);
      }
    }

    return false;
  }

  async function handlePreviewDocument(document) {
    const requestId = ++previewRequestId.current;
    setPreviewDocument(document);
    setDocumentPreview(null);
    setPreviewError("");
    setPreviewLoading(true);

    try {
      const preview = await fetchDocumentPreview(document.document_id);
      if (requestId === previewRequestId.current) {
        setDocumentPreview(preview);
      }
    } catch (error) {
      if (requestId === previewRequestId.current) {
        setPreviewError(error.message);
      }
    } finally {
      if (requestId === previewRequestId.current) {
        setPreviewLoading(false);
      }
    }
  }

  function closeDocumentPreview() {
    previewRequestId.current += 1;
    setPreviewDocument(null);
    setDocumentPreview(null);
    setPreviewLoading(false);
    setPreviewError("");
  }

  // ------------------------------------------------
  // Fetch Folders
  // ------------------------------------------------

  async function fetchFoldersData() {
    try {
      const data = await fetchFolders();
      const folderList = data.folders || [];
      setFolders(folderList);

      // Reset selectedFolderId if the selected folder no longer exists.
      if (
        selectedFolderId !== null &&
        !folderList.some((folder) => folder.folder_id === selectedFolderId)
      ) {
        setSelectedFolderId(null);
      }

      return true;
    } catch (error) {
      console.error("Folder fetch error:", error);
      return false;
    }
  }

  async function handleRenameFolder(folderId) {
    const folder = folders.find((item) => item.folder_id === folderId);
    if (!folder || folderActionBusy) return;

    const folderName = window.prompt("Rename folder:", folder.folder_name);
    if (folderName === null) return;

    const trimmedName = folderName.trim();
    if (!trimmedName) {
      setApiError("Folder name cannot be empty.");
      return;
    }
    if (trimmedName === folder.folder_name) return;
    const duplicateName = folders.some(
      (item) =>
        item.folder_id !== folderId &&
        item.folder_name.trim().toLowerCase() === trimmedName.toLowerCase()
    );
    if (duplicateName) {
      setApiError("A folder with this name already exists.");
      return;
    }

    setFolderActionBusy(true);
    setApiError("");
    try {
      await apiUpdateFolder(folderId, { folder_name: trimmedName });
      if (!(await fetchFoldersData())) {
        setApiError("Folder renamed, but the folder list could not be refreshed.");
        return;
      }
      setUploadMessageState(`Folder renamed to "${trimmedName}".`);
    } catch (error) {
      setApiError(error.message);
    } finally {
      setFolderActionBusy(false);
    }
  }

  async function handleDeleteFolder(folderId) {
    const folder = folders.find((item) => item.folder_id === folderId);
    if (!folder || folderActionBusy) return;

    const confirmed = window.confirm(
      `Permanently delete "${folder.folder_name}" and all documents in it?\n\n` +
        "The documents and their indexed content will be deleted. Any subfolders will become top-level folders."
    );
    if (!confirmed) return;

    setFolderActionBusy(true);
    setApiError("");
    try {
      const result = await apiDeleteFolder(folderId);
      if (selectedFolderId === folderId) {
        setSelectedFolderId(null);
      }

      const foldersRefreshed = await fetchFoldersData();
      const documentsRefreshed = await refreshDocuments();
      if (!foldersRefreshed || !documentsRefreshed) {
        setApiError("Folder deleted, but the folder or document list could not be refreshed.");
        return;
      }
      setUploadMessageState(
        `Folder "${folder.folder_name}" and ${result.documents_deleted} document(s) deleted.`
      );
    } catch (error) {
      setApiError(error.message);
    } finally {
      setFolderActionBusy(false);
    }
  }

  // ------------------------------------------------
  // Fetch Persistent Sessions (chat history)
  // ------------------------------------------------

  async function refreshSessions() {
    try {
      const data = await fetchSessions();

      if (!Array.isArray(data)) {
        throw new Error("Invalid session response.");
      }

      setChats(
        data.map((session) => ({
          id: session.session_id,
          title: session.title,
        }))
      );
    } catch (error) {
      setApiError(error.message);
    }
  }

  // ------------------------------------------------
  // Fetch Evaluation Metrics
  // ------------------------------------------------

  async function fetchMetricsData() {
    try {
      setMetricsLoading(true);
      setMetricsError("");

      const data = await fetchMetrics();

      setRetrievalMetrics(data.retrieval_metrics || {});
      setRagasMetrics(data.ragas_metrics || {});
      setMetricsTotalQuestions(data.total_questions || 0);
      setMetricsGeneratedAt(data.generated_at || null);
    } catch (error) {
      setMetricsError(error.message);
    } finally {
      setMetricsLoading(false);
    }
  }

  function handleLLMConfigChange(change) {
    if (change.deleted) {
      setLLMConfig((current) => {
        const configs = current.configs.filter(
          (config) => config.config_id !== change.config_id
        );
        return { configured: configs.length > 0, configs };
      });
      setSelectedModel((current) =>
        current === `custom:${change.config_id}`
          ? availableModels[0]?.name ||
            (llmConfig.configs || []).find(
              (config) => config.config_id !== change.config_id
            )?.config_id
              ? availableModels[0]?.name ||
                `custom:${(llmConfig.configs || []).find(
                  (config) => config.config_id !== change.config_id
                ).config_id}`
              : ""
          : current
      );
      return;
    }

    setLLMConfig((current) => {
      const configs = [
        ...current.configs.filter(
          (config) => config.config_id !== change.config_id
        ),
        change,
      ];
      return { configured: true, configs };
    });
    setSelectedModel(`custom:${change.config_id}`);
  }

  useEffect(() => {
    if (!currentUser) {
      setLLMConfig({ configured: false, configs: [] });
      setLLMConfigLoading(false);
      return undefined;
    }

    let cancelled = false;
    setLLMConfigLoading(true);

    async function loadLLMConfigs() {
      try {
        const data = await fetchLLMConfig();
        if (!cancelled) {
          const configs = Array.isArray(data.configs)
            ? data.configs
            : data.config_id
              ? [data]
              : [];
          setLLMConfig({ configured: configs.length > 0, configs });
          const configuredIds = new Set(
            configs.map((config) => `custom:${config.config_id}`)
          );
          setSelectedModel((current) =>
            current.startsWith("custom:") && !configuredIds.has(current)
              ? availableModels[0]?.name || ""
              : current
          );
        }
      } catch (error) {
        if (!cancelled) {
          setLLMConfig({ configured: false, configs: [] });
          setApiError(error.message);
        }
      } finally {
        if (!cancelled) setLLMConfigLoading(false);
      }
    }

    loadLLMConfigs();
    return () => {
      cancelled = true;
    };
  }, [currentUser]);

  useEffect(() => {
    let cancelled = false;

    async function initializeAuthentication() {
      try {
        const status = await fetchAuthSetupStatus();
        if (cancelled) return;

        setSetupRequired(status.setup_required);
        if (!status.setup_required) {
          try {
            const user = await fetchCurrentUser();
            if (!cancelled) setCurrentUser(user);
          } catch (error) {
            clearAuthToken();
            if (!cancelled && error.status !== 401) {
              setAuthError(error.message);
            }
          }
        }
      } catch (error) {
        if (!cancelled) setAuthError(error.message);
      } finally {
        if (!cancelled) setAuthLoading(false);
      }
    }

    initializeAuthentication();
    return () => {
      cancelled = true;
    };
  }, []);

  async function handleAuthentication(credentials) {
    setAuthSubmitting(true);
    setAuthError("");
    try {
      let user;
      if (credentials.isSignup) {
        user = setupRequired
          ? await setupFirstAdmin(credentials)
          : await signup(credentials);
      } else {
        user = await login(credentials);
      }
      setCurrentUser(user);
      setSetupRequired(false);
    } catch (error) {
      setAuthError(error.message);
    } finally {
      setAuthSubmitting(false);
    }
  }

  async function handleLogout() {
    try {
      await logout();
    } catch (error) {
      setApiError(error.message);
    } finally {
      clearAuthToken();
      sessionLoadRequest.current += 1;
      chatViewVersion.current += 1;
      hasAutoSelectedSession.current = false;
      setCurrentUser(null);
      setChats([]);
      setMessages([]);
      setActiveChat(null);
      setSessionId(null);
      setChatLimitReached(false);
      setUserPage(null);
      setReplyingTo(null);
      setApiError("");
      // Stop periodic document refresh on logout.
      if (documentRefreshInterval.current !== null) {
        window.clearInterval(documentRefreshInterval.current);
        documentRefreshInterval.current = null;
      }
    }
  }

  async function handleUpdateProfile(payload) {
    const user = await updateCurrentUser(payload);
    setCurrentUser(user);
    return user;
  }

  // ------------------------------------------------
  // Fetch Messages for a Session
  // ------------------------------------------------

  async function fetchSessionMessages(sessionIdParam) {
    if (!sessionIdParam) return;

    const requestId = ++sessionLoadRequest.current;
    setIsLoadingChat(true);

    try {
      const data = await apiFetchSessionMessages(sessionIdParam);
      if (requestId !== sessionLoadRequest.current) return;

      setMessages(
        (Array.isArray(data.messages) ? data.messages : []).map((msg) => ({
          id: msg.id,
          role: msg.role,
          content: msg.content,
          replyTo: msg.reply_to ?? null,
          latency: msg.latency,
          evaluation: msg.evaluation,
        }))
      );
      setSessionId(data.session_id);
      setChatLimitReached(Boolean(data.history_limit_reached));
      setApiError("");
    } catch (error) {
      if (requestId !== sessionLoadRequest.current) return;

      setApiError(error.message);
      setMessages([]);
      setChatLimitReached(false);
    } finally {
      if (requestId === sessionLoadRequest.current) {
        setIsLoadingChat(false);
      }
    }
  }

  async function handleEditMessage(messageId, content) {
    if (!sessionId) {
      throw new Error("Wait for the chat to finish loading before editing.");
    }

    const messageIndex = messages.findIndex(
      (message) => message.id === messageId
    );
    const userMessage = messages[messageIndex];
    const assistantMessage = messages[messageIndex + 1];
    if (
      !userMessage ||
      userMessage.role !== "user" ||
      !assistantMessage ||
      assistantMessage.role !== "assistant"
    ) {
      throw new Error("Could not find the answer associated with this question.");
    }

    const sourceOptions = getChatSourceOptions(content);
    const hasLaterQuestion = messages
      .slice(messageIndex + 1)
      .some((message) => message.role === "user");
    if (hasLaterQuestion) {
      void handleSendMessage(null, {
        questionOverride: content,
        sourceOptions,
      });
      return content;
    }

    const updated = await apiUpdateSessionMessage(
      sessionId,
      messageId,
      content
    ).catch((error) => {
      if (error.status === 409) {
        setChatLimitReached(true);
      }
      throw error;
    });
    setMessages((previous) =>
      previous.map((message) =>
        message.id === messageId
          ? { ...message, content: updated.content }
          : message
      )
    );
    void handleSendMessage(null, {
      sourceOptions,
      regeneration: {
        question: updated.content,
        userMessage: { ...userMessage, content: updated.content },
        assistantMessage,
      },
    });
    return updated.content;
  }

  // ------------------------------------------------
  // Delete Chat Session
  // ------------------------------------------------

  async function handleDeleteChat(chat) {
    if (!chat || !chat.id) return;

    const confirmed = window.confirm(
      `Are you sure you want to delete the chat "${chat.title}"?\n\nThis cannot be undone.`
    );

    if (!confirmed) return;

    try {
      await apiDeleteSession(chat.id);

      // Remove from local chats list
      setChats((previous) => previous.filter((c) => c.id !== chat.id));

      // If deleting the active chat, clear it
      if (activeChat === chat.id) {
        sessionLoadRequest.current += 1;
        chatViewVersion.current += 1;
        setIsLoadingChat(false);
        setActiveChat(null);
        setSessionId(null);
        setChatLimitReached(false);
        setMessages([]);
        setReplyingTo(null);
        setApiError("");
      }

      // Refresh session list
      await refreshSessions();
    } catch (error) {
      setApiError(error.message);
    }
  }

  // ------------------------------------------------
  // Delete Indexed Document
  // ------------------------------------------------

  async function handleDeleteDocument(document) {
    if (!document || deletingDocumentId || isUploading) {
      return;
    }

    const confirmed = window.confirm(
      `Are you sure you want to delete "${document.source}"?\n\n` +
        "This will remove the document and its indexed chunks from the knowledge base."
    );

    if (!confirmed) {
      return;
    }

    setDeletingDocumentId(document.document_id);
    setApiError("");

    try {
      await apiDeleteDocument(document.document_id);

      // Refresh documents and remove the deleted ID from the selected knowledge sources.
      const refreshed = await refreshDocuments();

      if (!refreshed) {
        setUploadMessageState(
          `${document.source} was deleted, but the document list could not be refreshed.`
        );
      } else {
        setUploadMessageState(
          `${document.source} was deleted successfully.`
        );
      }
    } catch (error) {
      console.error("Document deletion error:", error);
      setApiError(error.message);
    } finally {
      setDeletingDocumentId(null);
    }
  }

  // ------------------------------------------------
  // Fetch Installed Ollama Models
  // ------------------------------------------------

  useEffect(() => {
    if (!currentUser) return undefined;
    let cancelled = false;

    async function fetchModelsData() {
      try {
        setModelsLoading(true);
        setModelsError("");

        const data = await fetchModels();

        if (!Array.isArray(data.models)) {
          throw new Error("Invalid model response.");
        }

        if (cancelled) return;

        setAvailableModels(data.models);

        // Empty models list is expected when no central LLM backend is
        // configured — users can add their own model via the UI.
        if (data.models.length === 0) {
          setModelsError("");
        }

        const modelNames = data.models.map((model) => model.name);

        setSelectedModel((current) => {
          if (
            modelNames.includes(current) ||
            current.startsWith("custom:")
          ) {
            return current;
          }

          if (modelNames.includes("qwen3:8b")) {
            return "qwen3:8b";
          }

          return modelNames[0] || "";
        });
      } catch (error) {
        if (!cancelled) {
          setModelsError(error.message);
          setAvailableModels([]);
        }
      } finally {
        if (!cancelled) {
          setModelsLoading(false);
        }
      }
    }

    fetchModelsData();

    return () => {
      cancelled = true;
    };
  }, [currentUser]);

  // ------------------------------------------------
  // Initial Document Discovery
  // ------------------------------------------------

  useEffect(() => {
    if (!currentUser) return;
    async function initialize() {
      await refreshDocuments();
      await fetchFoldersData();
      await refreshSessions();
      await fetchMetricsData();
    }

    initialize();
  }, [currentUser]);

  // ------------------------------------------------
  // Periodic document list auto-refresh
  // (so newly indexed documents appear without manual refresh)
  // ------------------------------------------------

  useEffect(() => {
    if (!currentUser) return undefined;

    const intervalMs = 15000; // refresh every 15 seconds

    async function tick() {
      // Skip if a refresh is already in progress to avoid overlapping requests.
      if (!documentsLoading) {
        await refreshDocuments();
      }
    }

    documentRefreshInterval.current = window.setInterval(tick, intervalMs);

    return () => {
      if (documentRefreshInterval.current !== null) {
        window.clearInterval(documentRefreshInterval.current);
        documentRefreshInterval.current = null;
      }
    };
  }, [currentUser, documentsLoading]);

  // ------------------------------------------------
  // Auto-select most recent session on page load
  // ------------------------------------------------

  useEffect(() => {
    if (
      currentUser &&
      !hasAutoSelectedSession.current &&
      chats.length > 0 &&
      !activeChat &&
      !sessionId
    ) {
      hasAutoSelectedSession.current = true;
      const mostRecent = chats[0]; // Already sorted by updated_at DESC
      chatViewVersion.current += 1;
      setActiveChat(mostRecent.id);
      fetchSessionMessages(mostRecent.id);
    }
  }, [chats, activeChat, sessionId, currentUser]);

  // ------------------------------------------------
  // Keyboard shortcuts
  // ------------------------------------------------

  useEffect(() => {
    function handleKeyDown(event) {
      const isCtrlOrMeta = event.ctrlKey || event.metaKey;

      // ⌘K — New chat
      if (isCtrlOrMeta && event.key === "k") {
        event.preventDefault();
        handleNewChat();
        return;
      }

      // Ctrl+Enter / ⌘Enter — Send message
      if (
        isCtrlOrMeta &&
        event.key === "Enter" &&
        input.trim() &&
        !isSending &&
        !isLoadingChat
      ) {
        event.preventDefault();
        handleSendMessageRef.current({ preventDefault: () => {} });
        return;
      }

      // Escape — Clear reply
      if (event.key === "Escape" && replyingTo) {
        event.preventDefault();
        setReplyingTo(null);
        return;
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [input, isSending, isLoadingChat, replyingTo]);

  // ------------------------------------------------
  // Document Selection
  // ------------------------------------------------

  function handleSourceToggle(documentId) {
    setSelectedSources((previous) => {
      if (previous.includes(documentId)) {
        return previous.filter((id) => id !== documentId);
      }
      return [...previous, documentId];
    });
  }

  // ------------------------------------------------
  // Create Folder & Upload Document
  // ------------------------------------------------

  async function uploadPendingFileToFolder(folderId, folderName) {
    if (!pendingFile || isUploading) return;
    const fileName = pendingFile.name;
    setIsUploading(true);
    setUploadProgress(0);
    setUploadStage("Uploading document...");
    setUploadMessageState("");
    setApiError("");

    try {
      const result = await uploadDocument(pendingFile, folderId);
      setUploadStage("Reading document and preparing its index...");

      while (true) {
        const status = await fetchUploadStatus(result.upload_id);
        setUploadProgress(status.progress ?? 0);

        if (status.status === "completed") {
          setUploadProgress(100);
          setUploadStage("Finishing up...");
          setSelectedFolderId(folderId);
          const documentsRefreshed = await refreshDocuments(result.document_id);
          const foldersRefreshed = await fetchFoldersData();

          const completionMessage =
            status.stage === "unchanged"
              ? `"${fileName}" is unchanged and is already indexed in "${folderName}".`
              : `${result.source || fileName} uploaded successfully to "${folderName}" (${status.chunks} chunks indexed).`;
          setUploadMessageState(
            `${completionMessage}${
              documentsRefreshed && foldersRefreshed
                ? ""
                : " The lists could not be refreshed."
            }`
          );
          return;
        }

        if (status.status === "failed") {
          throw new Error(status.error || "Indexing failed.");
        }

        if (status.status === "queued") {
          setUploadStage(
            status.queue_position
              ? `Waiting in queue (position ${status.queue_position})...`
              : "Waiting in the indexing queue..."
          );
        } else if (
          status.status === "received" ||
          status.status === "processing" ||
          status.status === "indexing"
        ) {
          const totalChunks = status.total_chunks || 0;
          const stageLabels = {
            extracting: "Extracting document text...",
            checking_existing: "Checking for unchanged content...",
            chunking: "Preparing document chunks...",
            embedding_parents: "Embedding document sections...",
            embedding_chunks:
              totalChunks > 0
                ? `Indexing chunks ${status.chunks || 0} of ${totalChunks}...`
                : "Indexing document chunks...",
            saving: "Saving the search index...",
          };
          setUploadStage(
            stageLabels[status.stage] ||
              (status.status === "indexing"
                ? "Indexing document..."
                : "Preparing document...")
          );
        } else {
          throw new Error("The server returned an unknown upload status.");
        }

        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
    } catch (error) {
      setUploadProgress(0);
      setUploadStage("");
      setUploadMessageState(`Upload failed: ${error.message}`);
      throw error;
    } finally {
      setIsUploading(false);
    }
  }

  async function handleUploadToFolder(folderId) {
    const folder = folders.find((item) => item.folder_id === folderId);
    if (!folder) {
      throw new Error("Please select an existing folder.");
    }
    return uploadPendingFileToFolder(folderId, folder.folder_name);
  }

  async function handleCreateFolderAndUpload(folderName) {
    if (!pendingFile) return;
    const newFolder = await apiCreateFolder(folderName);
    await fetchFoldersData();
    return uploadPendingFileToFolder(newFolder.folder_id, newFolder.folder_name);
  }

  // ------------------------------------------------
  // New Conversation
  // ------------------------------------------------

  function handleNewChat() {
    setUserPage(null);
    sessionLoadRequest.current += 1;
    chatViewVersion.current += 1;
    setIsLoadingChat(false);
    hasAutoSelectedSession.current = true;
    setActiveChat(null);
    setSessionId(null); // Backend will create a new session on first message
    setMessages([]);
    setChatLimitReached(false);
    setApiError("");
    setInput("");
    setReplyingTo(null);
    setSelectedFile(null);
    setUploadMessageState("");
  }

  // ------------------------------------------------
  // Copy & Reply with assistant answer
  // ------------------------------------------------

  function handleReplyWith(message) {
    setReplyingTo({
      id: message.id,
      content: message.content,
      role: message.role,
    });
    textareaRef.current?.focus();
  }

  // ------------------------------------------------
  // Select Conversation
  // ------------------------------------------------

  async function handleSelectChat(chatId) {
    setUserPage(null);
    if (!chatId || chatId === activeChat) return;

    chatViewVersion.current += 1;
    setActiveChat(chatId);
    setSessionId(chatId);
    setMessages([]);
    setChatLimitReached(false);
    setApiError("");
    setReplyingTo(null);
    setSelectedFile(null);
    setUploadMessageState("");

    // Load existing messages from backend for this session
    await fetchSessionMessages(chatId);
  }

  // ------------------------------------------------
  // Send Question to FastAPI
  // ------------------------------------------------

  function getChatSourceOptions(question) {
    if (!selectedModel) {
      throw new Error("Please select an installed Ollama model.");
    }

    if (selectedFile) {
      throw new Error(
        "Please upload the selected document before asking a question."
      );
    }

    if (availableSources.length === 0) {
      throw new Error(
        "No indexed documents are available. Upload a document first."
      );
    }

    const mentionedFolder = findMentionedFolder(question, folders);
    if (!mentionedFolder && selectedSources.length === 0) {
      throw new Error("Select at least one knowledge source.");
    }

    const allSelected =
      selectedSources.length === availableSources.length &&
      availableSources.every((document) =>
        selectedSources.includes(document.document_id)
      );
    const folderDocuments = mentionedFolder
      ? availableSources.filter(
          (document) =>
            String(document.folder_id ?? "") ===
            String(mentionedFolder.folder_id)
        )
      : [];

    if (mentionedFolder && folderDocuments.length === 0) {
      throw new Error(
        `There are no indexed documents in the "${mentionedFolder.folder_name}" folder.`
      );
    }

    const sourceIds = mentionedFolder
      ? folderDocuments.map((document) => document.document_id)
      : allSelected
        ? undefined
        : [...selectedSources];

    return {
      source: allSelected ? null : undefined,
      source_ids: sourceIds,
    };
  }

  async function handleSendMessage(event, options = {}) {
    event?.preventDefault();

    const regeneration = options.regeneration ?? null;
    const question =
      regeneration?.question ?? options.questionOverride ?? input.trim();
    if (!question || isSending || isLoadingChat) {
      return;
    }

    let sourceOptions;
    try {
      sourceOptions =
        options.sourceOptions ??
        regeneration?.sourceOptions ??
        getChatSourceOptions(question);
    } catch (error) {
      setApiError(error.message);
      return;
    }

    const replyToId = regeneration
      ? regeneration.userMessage.replyTo
      : replyingTo?.id ?? null;
    const userMessage = regeneration?.userMessage ?? {
      id: crypto.randomUUID(),
      role: "user",
      content: question,
      replyTo: replyToId,
    };
    const requestChatId = activeChat;
    const requestViewVersion = chatViewVersion.current;

    if (regeneration) {
      setMessages((previous) =>
        previous.map((message) =>
          message.id === regeneration.assistantMessage.id
            ? {
                ...message,
                content: "",
                sources: [],
                trace: [],
                latency: null,
                evaluation: null,
                streaming: true,
              }
            : message
        )
      );
    } else {
      setMessages((previous) => [...previous, userMessage]);
      setInput("");
      setReplyingTo(null);
    }
    setIsSending(true);
    setApiError("");

    const assistantId =
      regeneration?.assistantMessage.id ?? crypto.randomUUID();
    if (!regeneration) {
      setMessages((previous) => [
        ...previous,
        {
          id: assistantId,
          role: "assistant",
          content: "",
          sources: [],
          streaming: true,
        },
      ]);
    }

    try {
      await chatStream(
        {
          message: question,
          session_id: sessionId,
          ...sourceOptions,
          reply_to: replyToId ?? undefined,
          ...(regeneration
            ? {
                edit_message_id: regeneration.userMessage.id,
                replace_assistant_message_id: assistantId,
              }
            : {}),
          search_mode: searchMode,
          agent_mode: agentMode,
          model: selectedModel,
          top_k: topK,
          reranking_enabled: rerankingEnabled,
          temperature: temperature,
          document_language: documentLanguage,
        },
        // onStart — stream generation has begun.
        () => {
          if (chatViewVersion.current === requestViewVersion) {
            setStreamStatus("Generating answer…");
          }
        },
        // onSources — retrieved sources arrived before tokens stream in.
        (sources, trace) => {
          if (chatViewVersion.current !== requestViewVersion) return;
          setStreamStatus("");
          const safeSources = Array.isArray(sources) ? sources : [];
          setMessages((previous) =>
            previous.map((msg) =>
              msg.id === assistantId
                ? {
                    ...msg,
                    sources: safeSources.map((source) => ({
                      name: source.source,
                      description:
                        source.page != null
                          ? `Page ${source.page}`
                          : "Retrieved document chunk",
                      content: source.content,
                    })),
                    trace: trace || [],
                  }
                : msg
            )
          );
        },
        // onStatus — retrieval/generation progress updates.
        (status) => {
          if (chatViewVersion.current === requestViewVersion) {
            setStreamStatus(status.message || status);
          }
        },
        // onToken — append each token to the streaming assistant message.
        (token) => {
          if (chatViewVersion.current !== requestViewVersion) return;

          setMessages((previous) =>
            previous.map((msg) =>
              msg.id === assistantId
                ? { ...msg, content: msg.content + token }
                : msg
            )
          );
        },
        // onComplete — finalize the assistant message.
        (complete) => {
          const title =
            question.length > 32 ? `${question.slice(0, 32)}...` : question;

          setChats((previous) => {
            if (previous.some((chat) => chat.id === complete.sessionId)) {
              return previous.map((chat) =>
                chat.id === complete.sessionId ? { ...chat, title } : chat
              );
            }
            return [{ id: complete.sessionId, title }, ...previous];
          });

          if (chatViewVersion.current === requestViewVersion) {
            setSessionId(complete.sessionId);
            setChatLimitReached(complete.historyLimitReached);
            setMessages((previous) =>
              previous.map((msg) => {
                if (msg.id === userMessage.id) {
                  return {
                    ...msg,
                    id: complete.userMessageId || msg.id,
                  };
                }
                if (msg.id === assistantId) {
                  return {
                    ...msg,
                    id: complete.assistantMessageId || msg.id,
                    streaming: false,
                    sources: (Array.isArray(complete.sources)
                      ? complete.sources
                      : []
                    ).map((source) => ({
                      name: source.source,
                      description:
                        source.page != null
                          ? `Page ${source.page}`
                          : "Retrieved document chunk",
                      content: source.content,
                    })),
                    trace: complete.trace || [],
                    latency: complete.latency,
                    evaluation: complete.evaluation,
                  };
                }
                return msg;
              })
            );
          }

          if (
            !requestChatId &&
            chatViewVersion.current === requestViewVersion
          ) {
            setActiveChat(complete.sessionId);
          }
          setStreamStatus("");
        },
        // onError — handle streaming failure.
        (error) => {
          if (chatViewVersion.current !== requestViewVersion) return;

          setStreamStatus("");
          setApiError(error.message);

          setMessages((previous) =>
            previous.map((msg) =>
              msg.id === assistantId
                ? {
                    ...msg,
                    streaming: false,
                    content:
                      msg.content ||
                      `I couldn't complete your request: ${error.message}`,
                    sources: [],
                  }
                : msg
            )
          );
        }
      );
    } catch (error) {
      if (chatViewVersion.current !== requestViewVersion) return;

      if (error.status === 409) {
        setChatLimitReached(true);
        setApiError("");
      } else {
        setApiError(error.message);
      }

      setMessages((previous) =>
        previous.map((msg) =>
          msg.id === assistantId
            ? regeneration
              ? { ...regeneration.assistantMessage, streaming: false }
              : {
                  ...msg,
                  streaming: false,
                  content:
                    msg.content ||
                    `I couldn't complete your request: ${error.message}`,
                  sources: [],
                }
            : msg
        )
      );
    } finally {
      setIsSending(false);
      setStreamStatus("");
    }
  }

  const handleSendMessageRef = useRef(handleSendMessage);
  handleSendMessageRef.current = handleSendMessage;

  function handleOpenUserPage(page) {
    setSettingsOpen(false);
    setMetricsOpen(false);
    setUserPage(page);
  }

  function handleExportChat(format) {
    const title =
      chats.find((chat) => chat.id === activeChat)?.title || "New chat";
    const exportMessages = messages
      .filter(
        (message) =>
          (message.role === "user" || message.role === "assistant") &&
          typeof message.content === "string" &&
          message.content.trim()
      )
      .map((message) => ({
        role: message.role,
        content: message.content,
        sources: Array.isArray(message.sources) ? message.sources : [],
      }));

    if (exportMessages.length === 0) return;

    const filename =
      title.replace(/[^a-z0-9._-]+/gi, "-").replace(/^-+|-+$/g, "") ||
      "chat";
    const sourceList = (sources) =>
      sources
        .map(
          (source) =>
            `- ${source.name || "Source"}${
              source.description ? ` (${source.description})` : ""
            }`
        )
        .join("\n");
    const textContent = exportMessages
      .map((message) => {
        const speaker = message.role === "assistant" ? "Assistant" : "You";
        const sourceText = message.sources.length
          ? `\n\nSources:\n${sourceList(message.sources)}`
          : "";
        return `${speaker}:\n${message.content}${sourceText}`;
      })
      .join("\n\n");
    const markdownContent = `# ${title}\n\n${exportMessages
      .map((message) => {
        const speaker = message.role === "assistant" ? "Assistant" : "You";
        const sourceMarkdown = message.sources.length
          ? `\n\n**Sources**\n\n${sourceList(message.sources)}`
          : "";
        return `## ${speaker}\n\n${message.content}${sourceMarkdown}`;
      })
      .join("\n\n")}`;

    setExportMenuOpen(false);
    setApiError("");

    if (format === "pdf") {
      const printWindow = window.open("", "_blank");
      if (!printWindow) {
        setApiError("Allow pop-ups to export this chat as a PDF.");
        return;
      }

      const escapeHtml = (value) =>
        String(value).replace(/[&<>"']/g, (character) => {
          const entities = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;",
          };
          return entities[character];
        });
      const printableMessages = exportMessages
        .map((message) => {
          const speaker =
            message.role === "assistant" ? "Assistant" : "You";
          const sources = message.sources.length
            ? `<p class="sources">Sources: ${escapeHtml(
                message.sources
                  .map((source) => source.name || "Source")
                  .join(", ")
              )}</p>`
            : "";
          return `<article><h2>${speaker}</h2><p>${escapeHtml(
            message.content
          ).replace(/\r?\n/g, "<br>")}</p>${sources}</article>`;
        })
        .join("");

      printWindow.document.open();
      printWindow.document.write(`<!doctype html>
        <html>
          <head>
            <meta charset="utf-8">
            <title>${escapeHtml(title)}</title>
            <style>
              body { color: #202124; font: 14px/1.6 Arial, sans-serif; margin: 40px auto; max-width: 760px; padding: 0 24px; }
              h1 { border-bottom: 1px solid #ddd; padding-bottom: 12px; }
              article { border-bottom: 1px solid #eee; padding: 14px 0; break-inside: avoid; }
              h2 { font-size: 15px; margin: 0 0 8px; }
              p { margin: 0; overflow-wrap: anywhere; }
              .sources { color: #666; font-size: 12px; margin-top: 10px; }
              @media print { body { margin: 0; max-width: none; } }
            </style>
          </head>
          <body><h1>${escapeHtml(title)}</h1>${printableMessages}</body>
        </html>`);
      printWindow.document.close();
      printWindow.addEventListener(
        "afterprint",
        () => printWindow.close(),
        { once: true }
      );
      window.setTimeout(() => {
        printWindow.focus();
        printWindow.print();
      }, 250);
      return;
    }

    const exportContent = {
      txt: {
        contents: textContent,
        mimeType: "text/plain;charset=utf-8",
      },
      md: {
        contents: markdownContent,
        mimeType: "text/markdown;charset=utf-8",
      },
      json: {
        contents: JSON.stringify(
          {
            title,
            sessionId: activeChat ?? sessionId,
            messages: exportMessages,
          },
          null,
          2
        ),
        mimeType: "application/json;charset=utf-8",
      },
    }[format];

    if (!exportContent) return;

    const objectUrl = URL.createObjectURL(
      new Blob([exportContent.contents], { type: exportContent.mimeType })
    );
    const downloadLink = document.createElement("a");
    downloadLink.href = objectUrl;
    downloadLink.download = `${filename}.${format}`;
    document.body.appendChild(downloadLink);
    downloadLink.click();
    downloadLink.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 0);
  }

  // ------------------------------------------------
  // Render
  // ------------------------------------------------

  if (authLoading) {
    return (
      <main className="auth-page">
        <div className="auth-loading">
          <span className="auth-loading-spinner" />
          <p>Checking secure access...</p>
        </div>
      </main>
    );
  }

  if (!currentUser) {
    return (
      <AuthScreen
        setupRequired={setupRequired}
        error={authError}
        submitting={authSubmitting}
        onSubmit={handleAuthentication}
      />
    );
  }

  return (
    <div className="app-shell">
      {/* Sidebar */}
      {sidebarOpen && (
        <Sidebar
          chats={chats}
          activeChat={activeChat}
          onNewChat={handleNewChat}
          onSelectChat={handleSelectChat}
          onClose={() => setSidebarOpen(false)}
          visibleSources={visibleSources}
          documentsLoading={documentsLoading}
          documentsError={documentsError}
          onDeleteDocument={handleDeleteDocument}
          onPreviewDocument={handlePreviewDocument}
          deletingDocumentId={deletingDocumentId}
          onDeleteChat={handleDeleteChat}
          deletingChatId={null}
          folders={folders}
          selectedFolderId={selectedFolderId}
          onFolderChange={setSelectedFolderId}
          onRenameFolder={handleRenameFolder}
          onDeleteFolder={handleDeleteFolder}
          folderActionBusy={folderActionBusy}
          userPage={userPage}
          onOpenUserPage={handleOpenUserPage}
          currentUser={currentUser}
          onLogout={handleLogout}
        />
      )}
      {sidebarOpen && (
        <button
          type="button"
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-label="Close navigation menu"
        />
      )}

      {/* Main Application */}
      <main className="main-area">
        {/* Top Navigation */}
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="icon-button"
              onClick={() => setSidebarOpen((value) => !value)}
              aria-label="Toggle sidebar"
            >
              {sidebarOpen ? <PanelLeftClose size={19} /> : <PanelLeft size={19} />}
            </button>
            <div className="breadcrumb">
              <span>Workspace</span>
              <ChevronRight size={14} />
              <strong>
                {userPage === "profile"
                  ? "Profile"
                  : userPage === "settings"
                    ? "User Settings"
                    : userPage === "users"
                      ? "Manage Users"
                    : "Chat"}
              </strong>
            </div>
          </div>

          {/* Model Selector */}
          {!userPage && (
            <div className="model-selector-wrapper">
              <div className="model-indicator">
                <span
                  className={`status-dot ${
                    selectedModel.startsWith("custom:")
                      ? "custom"
                      : availableModels.length === 0 &&
                        (llmConfig.configs || []).length === 0
                        ? "offline"
                        : ""
                  }`}
                />
                <select
                  className="model-select"
                  value={selectedModel}
                  onChange={(event) => setSelectedModel(event.target.value)}
                  disabled={
                    (modelsLoading && llmConfigLoading) ||
                    (!modelsLoading &&
                      availableModels.length === 0 &&
                      (llmConfig.configs || []).length === 0)
                  }
                  aria-label="Select language model"
                >
                  <option value="" disabled>
                    {modelsLoading ? "Loading models..." : "Select a model"}
                  </option>
                  {availableModels.map((model) => (
                    <option key={model.name} value={model.name}>
                      {model.name}
                    </option>
                  ))}
                  {(llmConfig.configs || []).map((config) => (
                    <option
                      key={config.config_id}
                      value={`custom:${config.config_id}`}
                    >
                      {config.model_name} · {config.provider}
                    </option>
                  ))}
                </select>
                {selectedModel.startsWith("custom:") && (
                  <button
                    type="button"
                    className="custom-llm-badge"
                    title="Custom LLM active"
                    aria-label="Custom LLM active"
                  >
                    Custom LLM
                  </button>
                )}
              </div>
              <span className="model-count">
                {modelsLoading
                  ? "Discovering models..."
                  : modelsError && (llmConfig.configs || []).length === 0
                    ? "No models available — add your own"
                    : `${availableModels.length + (llmConfig.configs || []).length} models available`}
              </span>
            </div>
          )}
        </header>

        {notificationMessage && (
          <div
            className={`upload-toast ${
              notificationIsError ? "upload-error" : "upload-success"
            }`}
            role={notificationIsError ? "alert" : "status"}
          >
            {notificationIsError ? (
              <AlertCircle size={16} />
            ) : (
              <CheckCircle size={16} />
            )}
            <span className="upload-message-text">{notificationMessage}</span>
            <button
              type="button"
              className="upload-message-close"
              onClick={() => {
                setApiError("");
                setUploadMessageState("");
              }}
              aria-label="Dismiss upload message"
            >
              <X size={15} />
            </button>
          </div>
        )}

        {userPage === "users" ? (
          <UserManagementPage
            currentUser={currentUser}
            onBackToChat={() => setUserPage(null)}
          />
        ) : userPage ? (
          <UserPages
            page={userPage}
            user={currentUser}
            availableModels={availableModels}
            selectedModel={selectedModel}
            setSelectedModel={setSelectedModel}
            searchMode={searchMode}
            setSearchMode={setSearchMode}
            rerankingEnabled={rerankingEnabled}
            setRerankingEnabled={setRerankingEnabled}
            theme={theme}
            setTheme={setTheme}
            onBackToChat={() => setUserPage(null)}
            onOpenProfile={() => setUserPage("profile")}
            onOpenSettings={() => setUserPage("settings")}
            onUpdateProfile={handleUpdateProfile}
            onOpenAdvancedSettings={() => {
              setUserPage(null);
              setSettingsOpen(true);
            }}
          />
        ) : (
          <section
            className={`chat-container${messages.length ? " has-messages" : ""}`}
          >
          {/* Chat Heading */}
          <div className="chat-heading">
            <div className="heading-icon">
              <Sparkles size={21} />
            </div>
            <div>
              <h1>How can I help you today?</h1>
              <p>Ask questions about your local documents.</p>
            </div>
            <div className="heading-actions">
              <button
                className="icon-button settings-toggle"
                onClick={() => {
                  setMetricsOpen(false);
                  setLlmConfigOpen(false);
                  setSettingsOpen((value) => !value);
                }}
                title="RAG configuration"
                aria-label="Toggle RAG configuration"
              >
                <SlidersHorizontal size={19} />
              </button>
              <div className="export-menu-wrapper" ref={exportMenuRef}>
                <button
                  type="button"
                  className="icon-button export-toggle"
                  onClick={() => setExportMenuOpen((value) => !value)}
                  disabled={
                    isSending ||
                    !messages.some(
                      (message) =>
                        (message.role === "user" ||
                          message.role === "assistant") &&
                        typeof message.content === "string" &&
                        message.content.trim()
                    )
                  }
                  title="Export chat"
                  aria-label="Export chat"
                  aria-expanded={exportMenuOpen}
                  aria-controls="chat-export-menu"
                >
                  <Download size={19} />
                </button>
                {exportMenuOpen && (
                  <div
                    className="export-format-menu"
                    id="chat-export-menu"
                    aria-label="Export format"
                  >
                    <button type="button" onClick={() => handleExportChat("pdf")}>
                      PDF
                    </button>
                    <button type="button" onClick={() => handleExportChat("txt")}>
                      Text (.txt)
                    </button>
                    <button type="button" onClick={() => handleExportChat("md")}>
                      Markdown (.md)
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExportChat("json")}
                    >
                      JSON (.json)
                    </button>
                  </div>
                )}
              </div>
              <button
                className="icon-button metrics-toggle"
                onClick={() => {
                  setSettingsOpen(false);
                  setLlmConfigOpen(false);
                  setMetricsOpen((value) => !value);
                }}
                title="Evaluation metrics"
                aria-label="Toggle evaluation metrics"
              >
                <Database size={19} />
              </button>
              <button
                className="icon-button llm-model-toggle"
                onClick={() => {
                  setSettingsOpen(false);
                  setMetricsOpen(false);
                  setLlmConfigOpen((value) => !value);
                }}
                title="Add your own model"
                aria-label="Toggle own model configuration"
                aria-expanded={llmConfigOpen}
              >
                <Bot size={19} />
              </button>
              <button
                className="icon-button upload-toggle"
                onClick={() => {
                  setSettingsOpen(false);
                  setMetricsOpen(false);
                  setLlmConfigOpen(false);
                  fileInputRef.current?.click();
                }}
                title="Upload document"
                aria-label="Upload document"
              >
                <FileUp size={19} />
              </button>
            </div>
          </div>

          {/* Error Messages */}
          {modelsError && (
            <div className="api-error">
              {modelsError}
            </div>
          )}
          {/* Messages */}
          <div className="messages-area" ref={messagesContainerRef}>
            {isLoadingChat && messages.length === 0 && (
              <>
                <div className="skeleton-message user-row">
                  <div className="skeleton-avatar" />
                  <div className="skeleton-content">
                    <div className="skeleton-text short skeleton-line" />
                    <div className="skeleton-text medium skeleton-line" />
                  </div>
                </div>
                <div className="skeleton-message assistant-row">
                  <div className="skeleton-avatar" />
                  <div className="skeleton-content">
                    <div className="skeleton-text long skeleton-line" />
                    <div className="skeleton-text short skeleton-line" />
                  </div>
                </div>
              </>
            )}
            {messages.length === 0 && !isSending && !isLoadingChat && (
              <div className="empty-chat">
                <Bot size={30} />
                <h3>Ready to explore your documents?</h3>
                <p>
                  Ask a question to start a conversation with your local RAG assistant.
                </p>
              </div>
            )}
            {searchQuery && (
              <div className="message-search">
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(event) => setSearchQuery(event.target.value)}
                  placeholder="Search messages…"
                  aria-label="Search messages"
                />
                <button
                  type="button"
                  className="icon-button clear-search"
                  onClick={() => setSearchQuery("")}
                  title="Clear search"
                >
                  <X size={16} />
                </button>
              </div>
            )}
            {messages
              .filter((message) => {
                if (!searchQuery) return true;
                const query = searchQuery.toLowerCase();
                return message.content.toLowerCase().includes(query);
              })
              .map((message) => {
              const replyContext =
                message.replyTo &&
                messages.find((m) => m.id === message.replyTo);
              const isRepliedTo = messages.some(
                (m) => m.replyTo === message.id
              );
              return (
                <Message
                  key={message.id}
                  message={message}
                  streaming={message.streaming}
                  latency={message.latency}
                  onReplyWith={handleReplyWith}
                  replyContext={replyContext}
                  isRepliedTo={isRepliedTo}
                  canEdit={
                    Boolean(sessionId) &&
                    !chatLimitReached &&
                    !isSending &&
                    !isLoadingChat
                  }
                  onEditMessage={handleEditMessage}
                  sources={message.sources}
                />
              );
            })}
          </div>

          {/* Stream status kept in state for reference; hidden from UI.
             The assistant message itself shows a subtle "is thinking"
             indicator via Message.jsx while streaming. */}

          {/* Composer */}
          <div className="composer-area">
            <input
              ref={fileInputRef}
              id="document-upload-input"
              className="file-input-hidden"
              type="file"
              accept=".pdf,.txt,.docx,.md"
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (!file) return;
                event.target.value = "";
                const extension = `.${file.name.split(".").pop().toLowerCase()}`;
                const allowed = [".pdf", ".txt", ".docx", ".md"];
                if (!allowed.includes(extension)) {
                  setUploadMessageState(
                    "Upload failed: Unsupported format. Please select PDF, TXT, DOCX, or MD."
                  );
                  return;
                }
                if (file.size > 20 * 1024 * 1024) {
                  setUploadMessageState(
                    "Upload failed: File size must not exceed 20 MB."
                  );
                  return;
                }
                if (file.size === 0) {
                  setUploadMessageState(
                    "Upload failed: The selected file is empty."
                  );
                  return;
                }
                setSelectedFile(file);
                setPendingFile(file);
                setFolderModalOpen(true);
              }}
              disabled={isUploading}
            />
            {replyingTo && (
              <div className="reply-banner">
                <div className="reply-banner-header">
                  <span className="reply-label">Replying to</span>
                  <span className="reply-author">
                    {replyingTo.role === "assistant" ? "Assistant" : "You"}
                  </span>
                  <button
                    type="button"
                    className="reply-clear"
                    onClick={() => setReplyingTo(null)}
                    aria-label="Clear reply"
                  >
                    <X size={16} />
                  </button>
                </div>
                <div className="reply-preview">
                  {stripMarkdown(replyingTo.content).slice(0, 120)}
                  {replyingTo.content.length > 120 && "…"}
                </div>
              </div>
            )}
            {chatLimitReached && (
              <div className="chat-limit-notice" role="status">
                <span>
                  This chat has reached its memory limit. Start a new chat to
                  continue.
                </span>
                <button onClick={handleNewChat} type="button">
                  New chat
                </button>
              </div>
            )}
            <ChatComposer
              input={input}
              setInput={setInput}
              isSending={isSending || isLoadingChat}
              chatLimitReached={chatLimitReached}
              isUploading={isUploading}
              onSend={handleSendMessage}
              searchMode={searchMode}
              setSearchMode={setSearchMode}
              textareaRef={textareaRef}
            />
            <p className="disclaimer">
              Your documents and AI processing stay on your local machine.
            </p>
          </div>
          </section>
        )}

        {/* Full-screen Overlay Panels */}
        {(settingsOpen || metricsOpen || llmConfigOpen) && (
          <div
            className="panel-backdrop"
            onClick={() => {
              setSettingsOpen(false);
              setMetricsOpen(false);
              setLlmConfigOpen(false);
            }}
          />
        )}

        {settingsOpen && (
          <div className="panel-fullscreen configuration-panel-wrapper">
            <button
              type="button"
              className="panel-close"
              onClick={() => setSettingsOpen(false)}
              aria-label="Close configuration"
            >
              <X size={20} />
            </button>
            <div className="panel-header">
              <SlidersHorizontal size={20} />
              <span>RAG Configuration</span>
            </div>
            <div className="panel-content">
              <ConfigurationPanel
                availableSources={visibleSources}
                selectedSources={selectedSources}
                onSourceToggle={handleSourceToggle}
                searchMode={searchMode}
                setSearchMode={setSearchMode}
                topK={topK}
                setTopK={setTopK}
                rerankingEnabled={rerankingEnabled}
                setRerankingEnabled={setRerankingEnabled}
                agentMode={agentMode}
                setAgentMode={setAgentMode}
                useQueryExpansion={useQueryExpansion}
                setUseQueryExpansion={setUseQueryExpansion}
                temperature={temperature}
                setTemperature={setTemperature}
                documentLanguage={documentLanguage}
                setDocumentLanguage={setDocumentLanguage}
                documentsLoading={documentsLoading}
                documentsError={documentsError}
              />
            </div>
          </div>
        )}

        {metricsOpen && (
          <div className="panel-fullscreen metrics-panel-wrapper">
            <button
              type="button"
              className="panel-close"
              onClick={() => setMetricsOpen(false)}
              aria-label="Close metrics"
            >
              <X size={20} />
            </button>
            <div className="panel-header">
              <Database size={20} />
              <span>Evaluation Metrics</span>
            </div>
            <div className="panel-content">
              <MetricsPanel
                retrievalMetrics={retrievalMetrics}
                ragasMetrics={ragasMetrics}
                metricsTotalQuestions={metricsTotalQuestions}
                metricsGeneratedAt={metricsGeneratedAt}
                metricsLoading={metricsLoading}
                metricsError={metricsError}
                fetchMetrics={fetchMetricsData}
              />
            </div>
          </div>
        )}

        {llmConfigOpen && (
          <div className="panel-fullscreen llm-config-panel-wrapper">
            <button
              type="button"
              className="panel-close"
              onClick={() => setLlmConfigOpen(false)}
              aria-label="Close own model configuration"
            >
              <X size={20} />
            </button>
            <div className="panel-header">
              <Bot size={20} />
              <span>Add Your Own Model</span>
            </div>
            <div className="panel-content">
              <LLMConfigPanel
                configs={llmConfig.configs}
                loading={llmConfigLoading}
                onConfigChange={handleLLMConfigChange}
              />
            </div>
          </div>
        )}

        {/* Upload Destination Modal */}
        {folderModalOpen && (
          <FolderModal
            isOpen={folderModalOpen}
            onClose={() => {
              setFolderModalOpen(false);
              setPendingFile(null);
              setSelectedFile(null);
              setUploadProgress(0);
              setUploadStage("");
            }}
            onFolderCreate={handleCreateFolderAndUpload}
            onUploadToFolder={handleUploadToFolder}
            folders={folders}
            fileName={pendingFile?.name}
            loading={isUploading}
            uploadProgress={uploadProgress}
            uploadStage={uploadStage}
          />
        )}
        {previewDocument && (
          <DocumentPreviewModal
            document={previewDocument}
            preview={documentPreview}
            loading={previewLoading}
            error={previewError}
            onClose={closeDocumentPreview}
          />
        )}
      </main>
    </div>
  );
}

export default App;
