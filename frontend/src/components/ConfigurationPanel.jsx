import {
  FileText,
  Database,
  Settings,
  SlidersHorizontal,
} from "lucide-react";

export function ConfigurationPanel({
  availableSources,
  selectedSources,
  onSourceToggle,
  searchMode,
  setSearchMode,
  topK,
  setTopK,
  rerankingEnabled,
  setRerankingEnabled,
  agentMode,
  setAgentMode,
  temperature,
  setTemperature,
  useQueryExpansion,
  setUseQueryExpansion,
  documentsLoading,
  documentsError,
  documentLanguage,
  setDocumentLanguage,
}) {
  const selectedVisibleSources = availableSources.filter((source) =>
    selectedSources.includes(source.document_id)
  ).length;

  return (
    <div className="configuration-panel">
      <div className="configuration-header">
        <div>
          <h3>RAG Configuration</h3>
          <p>Configure document selection and retrieval.</p>
        </div>
        <SlidersHorizontal size={19} />
      </div>

      {documentsLoading && (
        <p className="configuration-status">
          Loading indexed documents...
        </p>
      )}

      {documentsError && (
        <p className="configuration-error">{documentsError}</p>
      )}

      <div className="configuration-grid">
        {/* Knowledge Sources */}
        <div className="configuration-card">
          <div className="configuration-title">
            <FileText size={16} />
            <span>Knowledge sources</span>
          </div>

          {availableSources.length === 0 && !documentsLoading && (
            <small>No indexed documents found.</small>
          )}

          {availableSources.map((source) => (
            <label className="source-option" key={source.document_id}>
              <input
                type="checkbox"
                checked={selectedSources.includes(source.document_id)}
                onChange={() => onSourceToggle(source.document_id)}
              />
              <span>
                {source.source}
                <small>
                  {" "}· {source.chunks} chunks{" "}· {source.origin}
                </small>
              </span>
            </label>
          ))}

          <small>
            {selectedVisibleSources} of {availableSources.length} selected
          </small>
        </div>

        {/* Retrieval Settings */}
        <div className="configuration-card">
          <div className="configuration-title">
            <Database size={16} />
            <span>Retrieval settings</span>
          </div>

          <label className="setting-label">Retrieval mode</label>

          <select
            className="configuration-select"
            value={searchMode}
            onChange={(event) => setSearchMode(event.target.value)}
          >
            <option value="mmr">MMR</option>
            <option value="similarity">Similarity</option>
          </select>

          <label className="setting-label">Top-K: {topK}</label>

          <input
            type="range"
            min="2"
            max="20"
            value={topK}
            onChange={(event) => setTopK(Number(event.target.value))}
          />

          <label className="setting-toggle">
            <span>Enable reranking</span>
            <input
              type="checkbox"
              checked={rerankingEnabled}
              onChange={(event) => setRerankingEnabled(event.target.checked)}
            />
          </label>

          <label className="setting-toggle">
            <span>Agent mode (multi-hop)</span>
            <input
              type="checkbox"
              checked={agentMode}
              onChange={(event) => setAgentMode(event.target.checked)}
            />
          </label>

          <label className="setting-toggle">
            <span>Query expansion (multi-query RRF)</span>
            <input
              type="checkbox"
              checked={useQueryExpansion}
              onChange={(event) => setUseQueryExpansion(event.target.checked)}
            />
          </label>
        </div>

        {/* Generation Settings */}
        <div className="configuration-card">
          <div className="configuration-title">
            <Settings size={16} />
            <span>Generation settings</span>
          </div>

          <label className="setting-label">
            Temperature: {temperature.toFixed(1)}
          </label>

          <input
            type="range"
            min="0"
            max="1"
            step="0.1"
            value={temperature}
            onChange={(event) => setTemperature(Number(event.target.value))}
          />

          <small>
            Lower values generally produce more deterministic responses.
          </small>
        </div>

        {/* Language Settings */}
        <div className="configuration-card">
          <div className="configuration-title">
            <FileText size={16} />
            <span>Document Language</span>
          </div>

          <label className="setting-label">Document language</label>

          <select
            className="configuration-select"
            value={documentLanguage || "auto"}
            onChange={(event) => setDocumentLanguage(event.target.value)}
          >
            <option value="auto">Auto-detect</option>
            <option value="en">English</option>
            <option value="ne">Nepali (नेपाली)</option>
            <option value="hi">Hindi (हिन्दी)</option>
            <option value="multi">Multi-language</option>
          </select>

          <small>
            Select the primary language of your documents. Auto-detect will
            analyze each document individually. Mention "नेपाली" (Nepali) in
            queries for Nepali-specific retrieval.
          </small>
        </div>
      </div>
    </div>
  );
}

export default ConfigurationPanel;
