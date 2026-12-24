import {
  Database,
  RefreshCcw as Refresh,
} from "lucide-react";

export function MetricsPanel({
  retrievalMetrics,
  ragasMetrics,
  metricsTotalQuestions,
  metricsGeneratedAt,
  metricsLoading,
  metricsError,
  fetchMetrics,
}) {
  const formatMetric = (value) => {
    if (value === null || value === undefined) return "N/A";
    if (typeof value === "number") return value.toFixed(4);
    return String(value);
  };

  return (
    <div className="metrics-panel">
      <div className="metrics-header">
        <Database size={18} />
        <div>
          <span>Evaluation Metrics</span>
          <small>
            {metricsTotalQuestions} questions • {metricsGeneratedAt
              ? new Date(metricsGeneratedAt).toLocaleString()
              : "No data"}
          </small>
        </div>
      </div>

      {metricsLoading && (
        <p className="metrics-status">Loading metrics...</p>
      )}

      {metricsError && (
        <p className="metrics-error">{metricsError}</p>
      )}

      {!metricsLoading && !metricsError && (
        <>
          {Object.keys(retrievalMetrics).length === 0 &&
            Object.keys(ragasMetrics).length === 0 && (
            <div className="metrics-section">
              <div className="metrics-section-title">No Data</div>
              <div className="metrics-grid">
                <div className="metric-card">
                  <span className="metric-label">Status</span>
                  <span className="metric-value">No evaluation data</span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Retrieval</span>
                  <span className="metric-value">—</span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Ragas</span>
                  <span className="metric-value">—</span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Questions</span>
                  <span className="metric-value">0</span>
                </div>
              </div>
            </div>
          )}

          {Object.keys(retrievalMetrics).length > 0 && (
            <div className="metrics-section">
              <div className="metrics-section-title">Retrieval</div>
              <div className="metrics-grid">
                <div className="metric-card">
                  <span className="metric-label">Precision@K</span>
                  <span className="metric-value">
                    {formatMetric(retrievalMetrics.precision_at_k)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Recall@K</span>
                  <span className="metric-value">
                    {formatMetric(retrievalMetrics.recall_at_k)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">MRR</span>
                  <span className="metric-value">
                    {formatMetric(retrievalMetrics.mrr)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Hit Rate@K</span>
                  <span className="metric-value">
                    {formatMetric(retrievalMetrics.hit_rate_at_k)}
                  </span>
                </div>
              </div>
            </div>
          )}

          {Object.keys(ragasMetrics).length > 0 && (
            <div className="metrics-section">
              <div className="metrics-section-title">
                Ragas (LLM Evaluation)
              </div>
              <div className="metrics-grid">
                <div className="metric-card">
                  <span className="metric-label">Faithfulness</span>
                  <span className="metric-value">
                    {formatMetric(ragasMetrics.faithfulness)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Answer Relevancy</span>
                  <span className="metric-value">
                    {formatMetric(ragasMetrics.answer_relevancy)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Context Precision</span>
                  <span className="metric-value">
                    {formatMetric(ragasMetrics.context_precision)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Context Recall</span>
                  <span className="metric-value">
                    {formatMetric(ragasMetrics.context_recall)}
                  </span>
                </div>
              </div>
            </div>
          )}
          {retrievalMetrics.input_tokens != null &&
            retrievalMetrics.output_tokens != null && (
            <div className="metrics-section">
              <div className="metrics-section-title">Token Usage</div>
              <div className="metrics-grid">
                <div className="metric-card">
                  <span className="metric-label">Total Input Tokens</span>
                  <span className="metric-value">
                    {formatMetric(retrievalMetrics.input_tokens)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Total Output Tokens</span>
                  <span className="metric-value">
                    {formatMetric(retrievalMetrics.output_tokens)}
                  </span>
                </div>
                <div className="metric-card">
                  <span className="metric-label">Total Tokens</span>
                  <span className="metric-value">
                    {formatMetric(retrievalMetrics.total_tokens)}
                  </span>
                </div>
              </div>
            </div>
          )}
          <div className="metrics-actions">
            <button className="metric-refresh-button" onClick={fetchMetrics}>
              <Refresh size={14} />
              <span>Refresh</span>
            </button>
          </div>
        </>
      )}
    </div>
  );
}

export default MetricsPanel;
