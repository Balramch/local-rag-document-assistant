import { useState } from "react";

export function ErrorBoundary({ children, fallback }) {
  const [hasError, setHasError] = useState(null);

  if (hasError) {
    if (fallback) {
      return fallback({ error: hasError, resetError: setHasError });
    }
    return (
      <div className="error-boundary">
        <h3>Something went wrong</h3>
        <p>{hasError.message}</p>
        <button
          className="send-button"
          onClick={() => setHasError(null)}
        >
          Try again
        </button>
      </div>
    );
  }

  return children;
}

export default ErrorBoundary;
