/**
 * Centralized API client for the Local RAG Document Assistant.
 * All fetch calls go through this module so the base URL, error handling,
 * and request/response shaping live in one place.
 */

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8001";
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

export async function chatStream(requestBody, onToken, onComplete) {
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

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalSessionId = null;
  let finalUserMessageId = null;
  let finalAssistantMessageId = null;
  let finalSources = [];
  let finalTrace = [];
  let finalLatency = null;
  let finalEvaluation = null;
  let finalHistoryLimitReached = false;

  while (true) {
    const { done, value } = await reader.read();

    if (done) break;

    buffer += decoder.decode(value, { stream: true });

    const events = buffer.split("\n\n");
    buffer = events.pop() || "";

    for (const event of events) {
      if (!event.trim()) continue;

      const lines = event.split("\n");
      let eventType = "message";
      let eventData = "";

      for (const line of lines) {
        if (line.startsWith("event: ")) {
          eventType = line.slice(7);
        } else if (line.startsWith("data: ")) {
          eventData = line.slice(6);
        }
      }

      if (eventType === "complete") {
        try {
          const complete = JSON.parse(eventData);
          finalSessionId = complete.session_id;
          finalUserMessageId = complete.user_message_id;
          finalAssistantMessageId = complete.assistant_message_id;
          finalSources = complete.sources || [];
          finalTrace = complete.trace || [];
          finalLatency = complete.latency || null;
          finalEvaluation = complete.evaluation || null;
          finalHistoryLimitReached = Boolean(complete.history_limit_reached);
        } catch {
          // Ignore malformed complete event.
        }
        break;
      }

      if (eventData && eventData !== "[DONE]") {
        let token = eventData;
        if (eventData.startsWith('"') && eventData.endsWith('"')) {
          try {
            const decoded = JSON.parse(eventData);
            if (typeof decoded === "string") {
              token = decoded;
            }
          } catch (error) {
            if (!(error instanceof SyntaxError)) {
              throw error;
            }
          }
        }
        onToken(token);
      }
    }

    if (finalSessionId && finalSources.length > 0) {
      break;
    }
  }

  if (onComplete) {
    onComplete({
      sessionId: finalSessionId,
      userMessageId: finalUserMessageId,
      assistantMessageId: finalAssistantMessageId,
      sources: finalSources,
      trace: finalTrace,
      latency: finalLatency,
      evaluation: finalEvaluation,
      historyLimitReached: finalHistoryLimitReached,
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
