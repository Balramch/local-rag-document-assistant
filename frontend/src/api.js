/**
 * Centralized API client for the Local RAG Document Assistant.
 * All fetch calls go through this module so the base URL, error handling,
 * and request/response shaping live in one place.
 */

const configuredApiBase =
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8001";
const API_BASE_URL = configuredApiBase
  .replace(/\/+$/, "")
  .replace(/\/api$/, "");
const AUTH_TOKEN_KEY = "local-rag-auth-token";

function authHeaders() {
  const token = sessionStorage.getItem(AUTH_TOKEN_KEY);
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export function clearAuthToken() {
  sessionStorage.removeItem(AUTH_TOKEN_KEY);
}

class ApiError extends Error {
  constructor(message, status, data) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.data = data;
  }
}

async function request(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  const headers = {
    "Content-Type": "application/json",
    ...authHeaders(),
    ...options.headers,
  };

  const response = await fetch(url, { ...options, headers });

  // SSE streaming responses are not JSON — return the Response object.
  if (options.stream) {
    return response;
  }

  let data;
  try {
    data = await response.json();
  } catch {
    data = {};
  }

  if (!response.ok) {
    throw new ApiError(
      data.detail || `Request failed: HTTP ${response.status}`,
      response.status,
      data
    );
  }

  return data;
}

/* ------------------------------------------------------------------ */
/* Models                                                             */
/* ------------------------------------------------------------------ */

export async function fetchModels() {
  return request("/api/models");
}

/* ------------------------------------------------------------------ */
/* Documents                                                          */
/* ------------------------------------------------------------------ */

export async function fetchDocuments() {
  return request("/api/documents");
}

export async function fetchDocumentPreview(documentId) {
  return request(
    `/api/documents/${encodeURIComponent(documentId)}/preview`
  );
}

export async function uploadDocument(file, folderId = null) {
  const formData = new FormData();
  formData.append("file", file);
  if (folderId) {
    formData.append("folder_id", folderId);
  }

  const response = await fetch(`${API_BASE_URL}/api/documents/upload`, {
    method: "POST",
    headers: authHeaders(),
    body: formData,
  });

  if (!response.ok) {
    let data = {};
    try {
      data = await response.json();
    } catch {
      // ignore
    }
    throw new ApiError(
      data.detail || `Upload failed: HTTP ${response.status}`,
      response.status,
      data
    );
  }

  return response.json();
}

export async function fetchUploadStatus(uploadId) {
  return request(
    `/api/documents/upload/${encodeURIComponent(uploadId)}/status`
  );
}

export async function deleteDocument(documentId) {
  const response = await fetch(
    `${API_BASE_URL}/api/documents/${encodeURIComponent(documentId)}`,
    { method: "DELETE", headers: authHeaders() }
  );

  if (!response.ok) {
    let data = {};
    try {
      data = await response.json();
    } catch {
      // ignore
    }
    throw new ApiError(
      data.detail || `Delete failed: HTTP ${response.status}`,
      response.status,
      data
    );
  }

  return response.json();
}

/* ------------------------------------------------------------------ */
/* Sessions / Chat History                                            */
/* ------------------------------------------------------------------ */

export async function fetchSessions() {
  return request("/api/sessions");
}

export async function fetchSessionMessages(sessionId) {
  return request(`/api/sessions/${encodeURIComponent(sessionId)}`);
}

export async function updateSessionMessage(sessionId, messageId, content) {
  return request(
    `/api/sessions/${encodeURIComponent(sessionId)}/messages/${encodeURIComponent(messageId)}`,
    {
      method: "PATCH",
      body: JSON.stringify({ content }),
    }
  );
}

export async function deleteSession(sessionId) {
  const response = await fetch(
    `${API_BASE_URL}/api/sessions/${encodeURIComponent(sessionId)}`,
    { method: "DELETE", headers: authHeaders() }
  );

  if (!response.ok) {
    let data = {};
    try {
      data = await response.json();
    } catch {
      // ignore
    }
    throw new ApiError(
      data.detail || `Delete failed: HTTP ${response.status}`,
      response.status,
      data
    );
  }

  return response.json();
}

/* ------------------------------------------------------------------ */
/* Chat                                                               */
/* ------------------------------------------------------------------ */

export async function chatStream(requestBody, onStart, onSources, onStatus, onToken, onComplete, onError) {
  const response = await fetch(`${API_BASE_URL}/api/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(),
    },
    body: JSON.stringify(requestBody),
  });

  if (!response.ok) {
    let data = {};
    try {
      data = await response.json();
    } catch {
      // ignore
    }
    throw new ApiError(
      data.detail || `Chat request failed: HTTP ${response.status}`,
      response.status,
      data
    );
  }

  if (!response.body) {
    throw new ApiError("Chat stream returned an empty response.", response.status, {});
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completeEvent = null;
  let streamFailed = false;

  function reportStreamError(error) {
    if (onError) {
      onError(error);
      return;
    }
    throw error;
  }

  function processEvent(event) {
    if (!event.trim()) return false;

    let eventType = "message";
    const dataLines = [];
    for (const line of event.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventType = line.slice(6).trimStart();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).replace(/^ /, ""));
      }
    }

    const eventData = dataLines.join("\n");
    if (eventType === "complete") {
      try {
        completeEvent = JSON.parse(eventData);
        if (
          !completeEvent ||
          typeof completeEvent !== "object" ||
          !completeEvent.session_id
        ) {
          throw new Error("The chat stream completed without a session ID.");
        }
      } catch (error) {
        reportStreamError(
          new ApiError(error.message, response.status, { eventData })
        );
        streamFailed = true;
      }
      return true;
    }

    if (eventType === "error") {
      let errorData = {};
      try {
        errorData = JSON.parse(eventData);
      } catch {
        errorData = { message: eventData };
      }
      if (!errorData || typeof errorData !== "object") {
        errorData = { message: String(errorData || eventData) };
      }
      const message =
        errorData.message || errorData.detail || "Chat stream failed.";
      reportStreamError(new ApiError(message, response.status, errorData));
      streamFailed = true;
      return true;
    }

    if (eventType === "started") {
      let data = {};
      try {
        data = JSON.parse(eventData);
      } catch {
        data = { message: eventData };
      }
      if (onStart) {
        onStart(data);
      }
      return false;
    }

    if (eventType === "sources") {
      let data = {};
      try {
        data = JSON.parse(eventData);
      } catch {
        data = {};
      }
      if (onSources) {
        onSources(
          Array.isArray(data.sources) ? data.sources : [],
          Array.isArray(data.trace) ? data.trace : []
        );
      }
      return false;
    }

    if (eventType === "status") {
      let data = {};
      try {
        data = JSON.parse(eventData);
      } catch {
        data = { message: eventData };
      }
      if (onStatus) {
        onStatus(data);
      }
      return false;
    }

    if (eventData && eventData !== "[DONE]") {
      let token = eventData;
      try {
        const decoded = JSON.parse(eventData);
        if (typeof decoded === "string") token = decoded;
      } catch {
        // Non-JSON data is accepted for compatibility with plain-text SSE.
      }
      onToken(token);
    }
    return false;
  }

  function consumeEvents(final = false) {
    const boundary = /\r?\n\r?\n/;
    let match;
    while ((match = boundary.exec(buffer)) !== null) {
      const event = buffer.slice(0, match.index);
      buffer = buffer.slice(match.index + match[0].length);
      if (processEvent(event)) return true;
    }

    if (final && buffer.trim()) {
      const lastEvent = buffer;
      buffer = "";
      return processEvent(lastEvent);
    }
    return false;
  }

  while (true) {
    const { done, value } = await reader.read();

    if (done) {
      buffer += decoder.decode();
      consumeEvents(true);
      break;
    }

    buffer += decoder.decode(value, { stream: true });
    if (consumeEvents()) break;
  }

  if (streamFailed) return;
  if (!completeEvent) {
    reportStreamError(
      new ApiError("Chat stream ended before completion.", response.status, {})
    );
    return;
  }

  if (onComplete) {
    onComplete({
      sessionId: completeEvent.session_id,
      userMessageId: completeEvent.user_message_id,
      assistantMessageId: completeEvent.assistant_message_id,
      sources: completeEvent.sources || [],
      trace: completeEvent.trace || [],
      latency: completeEvent.latency || null,
      evaluation: completeEvent.evaluation || null,
      historyLimitReached: Boolean(completeEvent.history_limit_reached),
    });
  }
}

/* ------------------------------------------------------------------ */
/* Metrics                                                            */
/* ------------------------------------------------------------------ */

export async function fetchMetrics() {
  return request("/api/metrics");
}

export async function fetchMetricsHistory(metricName = null, limit = 50) {
  const params = new URLSearchParams();
  if (metricName) params.append("metric_name", metricName);
  params.append("limit", String(limit));
  return request(`/api/metrics/history?${params}`);
}

export async function fetchMetricsBySource() {
  return request("/api/metrics/by-source");
}

/* ------------------------------------------------------------------ */
/* Semantic Cache                                                     */
/* ------------------------------------------------------------------ */

export async function fetchSemanticCacheStats() {
  return request("/api/cache/semantic/stats");
}

export async function clearSemanticCache() {
  return request("/api/cache/semantic/clear", { method: "POST" });
}

/* ------------------------------------------------------------------ */
/* Retrieval Evaluation                                               */
/* ------------------------------------------------------------------ */

export async function runRetrievalEvaluation(k = 5, searchMode = "mmr", dataset = null) {
  const params = new URLSearchParams();
  params.append("k", String(k));
  params.append("search_mode", searchMode);
  if (dataset) params.append("dataset", dataset);
  return request(`/api/eval/retrieve?${params}`, { method: "POST" });
}

/* ------------------------------------------------------------------ */
/* Evaluation                                                         */
/* ------------------------------------------------------------------ */

export async function runEvaluation(retrievalOnly = false) {
  const params = new URLSearchParams();
  if (retrievalOnly) params.append("retrieval_only", "true");
  return request("/api/eval/run", {
    method: "POST",
    body: JSON.stringify({}),
  });
}

/* ------------------------------------------------------------------ */
/* Folders                                                            */
/* ------------------------------------------------------------------ */

export async function fetchFolders() {
  return request("/api/folders");
}

export async function fetchFoldersTree() {
  return request("/api/folders/tree");
}

export async function createFolder(folderName, parentFolderId = null, color = "#3b82f6") {
  return request("/api/folders", {
    method: "POST",
    body: JSON.stringify({ folder_name: folderName, parent_folder_id: parentFolderId, color }),
  });
}

export async function updateFolder(folderId, updates) {
  return request(`/api/folders/${folderId}`, {
    method: "PUT",
    body: JSON.stringify(updates),
  });
}

export async function deleteFolder(folderId) {
  return request(`/api/folders/${folderId}`, {
    method: "DELETE",
  });
}

export async function fetchFolderDocuments(folderId) {
  return request(`/api/folders/${folderId}/documents`);
}

/* ------------------------------------------------------------------ */
/* Authentication and users                                           */
/* ------------------------------------------------------------------ */

export async function fetchAuthSetupStatus() {
  return request("/api/auth/setup-status");
}

export async function setupFirstAdmin(payload) {
  const data = await request("/api/auth/setup", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  sessionStorage.setItem(AUTH_TOKEN_KEY, data.token);
  return data.user;
}

export async function login(payload) {
  const data = await request("/api/auth/login", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  sessionStorage.setItem(AUTH_TOKEN_KEY, data.token);
  return data.user;
}

export async function signup(payload) {
  const data = await request("/api/auth/signup", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  sessionStorage.setItem(AUTH_TOKEN_KEY, data.token);
  return data.user;
}

export async function fetchCurrentUser() {
  return request("/api/auth/me");
}

export async function updateCurrentUser(payload) {
  return request("/api/auth/me", {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export async function fetchLLMConfig() {
  return request("/api/llm-config");
}

export async function saveLLMConfig(payload) {
  const data = await request("/api/llm-config", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return data;
}

export async function deleteLLMConfig(configId) {
  const path = configId
    ? `/api/llm-config/${encodeURIComponent(configId)}`
    : "/api/llm-config";
  const data = await request(path, {
    method: "DELETE",
  });
  return data;
}

export async function logout() {
  try {
    return await request("/api/auth/logout", { method: "POST" });
  } finally {
    clearAuthToken();
  }
}

export async function fetchUsers() {
  return request("/api/users");
}

export async function createUser(payload) {
  return request("/api/users", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function updateUser(userId, payload) {
  return request(`/api/users/${encodeURIComponent(userId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export async function deleteUser(userId) {
  return request(`/api/users/${encodeURIComponent(userId)}`, {
    method: "DELETE",
  });
}

export { ApiError };
