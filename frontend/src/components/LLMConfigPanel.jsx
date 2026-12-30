import { useState } from "react";
import {
  AlertCircle,
  Bot,
  Check,
  Eye,
  EyeOff,
  KeyRound,
  LoaderCircle,
  Plus,
  Save,
  Trash2,
  X,
} from "lucide-react";
import {
  deleteLLMConfig,
  saveLLMConfig,
} from "../api";

const PROVIDERS = [
  { value: "openai", label: "OpenAI", model: "", baseUrl: "" },
  { value: "anthropic", label: "Anthropic", model: "", baseUrl: "" },
  { value: "google", label: "Google", model: "", baseUrl: "" },
  { value: "groq", label: "Groq", model: "", baseUrl: "" },
  { value: "custom", label: "OpenAI-compatible", model: "", baseUrl: "" },
];

const PROVIDER_LABELS = Object.fromEntries(
  PROVIDERS.map(({ value, label }) => [value, label])
);

export default function LLMConfigPanel({
  configs = [],
  loading = false,
  onConfigChange,
}) {
  const [formOpen, setFormOpen] = useState(false);
  const [editingConfigId, setEditingConfigId] = useState(null);
  const [provider, setProvider] = useState("openai");
  const [apiKey, setApiKey] = useState("");
  const [modelName, setModelName] = useState("");
  const [baseURL, setBaseURL] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [deletingConfigId, setDeletingConfigId] = useState(null);
  const [error, setError] = useState("");

  function startAdding() {
    setEditingConfigId(null);
    setProvider("openai");
    setApiKey("");
    setModelName(PROVIDERS[0].model);
    setBaseURL("");
    setShowKey(false);
    setError("");
    setFormOpen(true);
  }

  function startEditing(config) {
    setEditingConfigId(config.config_id);
    setProvider(config.provider);
    setApiKey("");
    setModelName(config.model_name);
    setBaseURL(config.base_url || "");
    setShowKey(false);
    setError("");
    setFormOpen(true);
  }

  function closeForm() {
    setFormOpen(false);
    setError("");
  }

  async function handleSave(event) {
    event.preventDefault();
    setError("");
    setSubmitting(true);

    try {
      if (!provider || !apiKey.trim() || !modelName.trim()) {
        setError("Provider, API key, and model name are required.");
        return;
      }

      const result = await saveLLMConfig({
        ...(editingConfigId && { config_id: editingConfigId }),
        provider,
        api_key: apiKey.trim(),
        model_name: modelName.trim(),
        ...(baseURL.trim() && { base_url: baseURL.trim() }),
      });
      setApiKey("");
      setFormOpen(false);
      onConfigChange?.(result);
    } catch (err) {
      setError(err.message || "Unable to save this model configuration.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleDelete(config) {
    if (!window.confirm(`Remove ${config.model_name} and its saved API key?`)) {
      return;
    }

    setError("");
    setDeletingConfigId(config.config_id);
    try {
      await deleteLLMConfig(config.config_id);
      onConfigChange?.({ config_id: config.config_id, deleted: true });
      if (editingConfigId === config.config_id) closeForm();
    } catch (err) {
      setError(err.message || "Unable to remove this model configuration.");
    } finally {
      setDeletingConfigId(null);
    }
  }

  return (
    <div className="llm-config">
      <section className="llm-config-intro">
        <div className="llm-config-intro-icon">
          <Bot size={22} />
        </div>
        <div className="llm-config-intro-copy">
          <div className="llm-config-eyebrow">PERSONAL MODEL PROVIDERS</div>
          <h2>Connect your own model</h2>
          <p>
            Add a provider and API key. Credentials are encrypted and stay on
            your server; choose a connected model from the chat selector.
          </p>
        </div>
        {!formOpen && (
          <button
            type="button"
            className="llm-primary-button llm-add-button"
            onClick={startAdding}
          >
            <Plus size={16} />
            <span>Add model</span>
          </button>
        )}
      </section>

      {error && (
        <div className="llm-config-error" role="alert">
          <AlertCircle size={17} />
          <span>{error}</span>
        </div>
      )}

      {formOpen && (
        <form className="llm-config-form" onSubmit={handleSave}>
          <div className="llm-form-heading">
            <div>
              <h3>{editingConfigId ? "Edit model" : "Add a model"}</h3>
              <p>Enter the provider details and credentials below.</p>
            </div>
            <button
              type="button"
              className="llm-icon-button"
              onClick={closeForm}
              aria-label="Close model form"
              disabled={submitting}
            >
              <X size={18} />
            </button>
          </div>

          <div className="llm-form-grid">
            <label className="llm-field">
              <span>Provider</span>
              <select
                value={provider}
                onChange={(event) => {
                  const nextProvider = event.target.value;
                  setProvider(nextProvider);
                  const selectedProvider = PROVIDERS.find(
                    (item) => item.value === nextProvider
                  );
                  if (selectedProvider) {
                    setModelName(selectedProvider.model);
                    setBaseURL(selectedProvider.baseUrl || "");
                  }
                }}
              >
                {PROVIDERS.map((item) => (
                  <option key={item.value} value={item.value}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="llm-field">
              <span>Model name</span>
              <input
                type="text"
                value={modelName}
                onChange={(event) => setModelName(event.target.value)}
                placeholder="e.g. gpt-4o-mini, openai/gpt-oss-120b, claude-3-5-sonnet"
                autoComplete="off"
              />
            </label>

            <label className="llm-field llm-field-wide">
              <span>
                API key
                {editingConfigId && (
                  <small>Enter a new key to replace the saved one.</small>
                )}
              </span>
              <div className="llm-key-input">
                <KeyRound size={16} />
                <input
                  type={showKey ? "text" : "password"}
                  value={apiKey}
                  onChange={(event) => setApiKey(event.target.value)}
                  placeholder="Paste your provider API key"
                  autoComplete="new-password"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((visible) => !visible)}
                  aria-label={showKey ? "Hide API key" : "Show API key"}
                >
                  {showKey ? <EyeOff size={16} /> : <Eye size={16} />}
                </button>
              </div>
            </label>

            {provider === "custom" && (
              <label className="llm-field llm-field-wide">
                <span>API base URL</span>
                <input
                  type="url"
                  value={baseURL}
                  onChange={(event) => setBaseURL(event.target.value)}
                  placeholder="https://api.example.com/v1/chat/completions"
                  autoComplete="url"
                />
                <small>
                  Full chat-completions endpoint for an OpenAI-compatible API.
                </small>
              </label>
            )}
          </div>

          <div className="llm-form-footer">
            <p>
              <KeyRound size={14} />
              Your API key is never shown again after saving.
            </p>
            <div>
              <button
                type="button"
                className="llm-secondary-button"
                onClick={closeForm}
                disabled={submitting}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="llm-primary-button"
                disabled={submitting}
              >
                {submitting ? (
                  <LoaderCircle className="llm-spinner" size={16} />
                ) : (
                  <Save size={16} />
                )}
                <span>{submitting ? "Saving..." : "Save model"}</span>
              </button>
            </div>
          </div>
        </form>
      )}

      <div className="llm-model-list-heading">
        <div>
          <h3>Saved models</h3>
          <span>
            {loading
              ? "Loading your saved models..."
              : `${configs.length} ${configs.length === 1 ? "model" : "models"} connected`}
          </span>
        </div>
        <span className="llm-model-count">{configs.length}</span>
      </div>

      {loading ? (
        <div className="llm-empty-state">
          <LoaderCircle className="llm-spinner" size={22} />
          <span>Loading saved models...</span>
        </div>
      ) : configs.length > 0 ? (
        <div className="llm-model-grid">
          {configs.map((config) => (
            <article className="llm-model-card" key={config.config_id}>
              <div className="llm-model-card-top">
                <div className="llm-provider-icon">
                  <Bot size={18} />
                </div>
                <span className="llm-connected-badge">
                  <Check size={12} />
                  Configured
                </span>
              </div>
              <h4 title={config.model_name}>{config.model_name}</h4>
              <p>{PROVIDER_LABELS[config.provider] || config.provider}</p>
              <div className="llm-model-card-meta">
                <KeyRound size={13} />
                <span>
                  {config.has_api_key ? "API key saved securely" : "No API key"}
                </span>
                {config.base_url && <span className="llm-custom-endpoint">Custom endpoint</span>}
              </div>
              <div className="llm-model-card-actions">
                <button
                  type="button"
                  className="llm-secondary-button"
                  onClick={() => startEditing(config)}
                  disabled={deletingConfigId === config.config_id}
                >
                  Edit
                </button>
                <button
                  type="button"
                  className="llm-danger-button"
                  onClick={() => handleDelete(config)}
                  disabled={deletingConfigId === config.config_id}
                  aria-label={`Remove ${config.model_name}`}
                >
                  {deletingConfigId === config.config_id ? (
                    <LoaderCircle className="llm-spinner" size={15} />
                  ) : (
                    <Trash2 size={15} />
                  )}
                  <span>Remove</span>
                </button>
              </div>
            </article>
          ))}
        </div>
      ) : (
        <div className="llm-empty-state">
          <div className="llm-empty-icon">
            <KeyRound size={21} />
          </div>
          <strong>No custom models connected yet</strong>
          <span>Add a provider to make its models available in the chat selector.</span>
          {!formOpen && (
            <button
              type="button"
              className="llm-secondary-button"
              onClick={startAdding}
            >
              <Plus size={15} />
              Add your first model
            </button>
          )}
        </div>
      )}
    </div>
  );
}
