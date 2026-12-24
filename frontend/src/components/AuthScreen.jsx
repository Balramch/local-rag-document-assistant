import { useState } from "react";
import {
  AlertCircle,
  KeyRound,
  LoaderCircle,
  Mail,
  ShieldCheck,
  UserRound,
} from "lucide-react";

export default function AuthScreen({
  setupRequired,
  error,
  submitting,
  onSubmit,
}) {
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [passwordError, setPasswordError] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    setPasswordError("");
    if (setupRequired && password !== confirmPassword) {
      setPasswordError("Passwords do not match.");
      return;
    }

    await onSubmit({
      ...(setupRequired ? { name } : {}),
      email,
      password,
    });
  }

  return (
    <main className="auth-page">
      <section className="auth-card">
        <div className="auth-brand-icon">
          {setupRequired ? <ShieldCheck size={25} /> : <KeyRound size={25} />}
        </div>
        <p className="auth-eyebrow">LOCAL RAG DOCUMENT ASSISTANT</p>
        <h1>{setupRequired ? "Set up your workspace" : "Welcome back"}</h1>
        <p className="auth-description">
          {setupRequired
            ? "Create the administrator account to secure this workspace."
            : "Sign in to access your documents and private chat history."}
        </p>

        {(error || passwordError) && (
          <div className="auth-error" role="alert">
            <AlertCircle size={17} />
            <span>{passwordError || error}</span>
          </div>
        )}

        <form className="auth-form" onSubmit={handleSubmit}>
          {setupRequired && (
            <label>
              <span>Name</span>
              <div className="auth-input-wrap">
                <UserRound size={17} />
                <input
                  autoComplete="name"
                  maxLength={120}
                  onChange={(event) => setName(event.target.value)}
                  placeholder="Your name"
                  required
                  value={name}
                />
              </div>
            </label>
          )}

          <label>
            <span>Email</span>
            <div className="auth-input-wrap">
              <Mail size={17} />
              <input
                autoComplete="email"
                maxLength={254}
                onChange={(event) => setEmail(event.target.value)}
                placeholder="you@example.com"
                required
                type="email"
                value={email}
              />
            </div>
          </label>

          <label>
            <span>Password</span>
            <div className="auth-input-wrap">
              <KeyRound size={17} />
              <input
                autoComplete={setupRequired ? "new-password" : "current-password"}
                minLength={setupRequired ? 12 : 1}
                onChange={(event) => setPassword(event.target.value)}
                placeholder={
                  setupRequired ? "At least 12 characters" : "Enter your password"
                }
                required
                type="password"
                value={password}
              />
            </div>
          </label>

          {setupRequired && (
            <label>
              <span>Confirm password</span>
              <div className="auth-input-wrap">
                <KeyRound size={17} />
                <input
                  autoComplete="new-password"
                  minLength={12}
                  onChange={(event) => setConfirmPassword(event.target.value)}
                  placeholder="Re-enter your password"
                  required
                  type="password"
                  value={confirmPassword}
                />
              </div>
            </label>
          )}

          <button className="auth-submit" disabled={submitting} type="submit">
            {submitting && <LoaderCircle className="auth-spinner" size={17} />}
            {submitting
              ? "Please wait..."
              : setupRequired
                ? "Create administrator"
                : "Sign in"}
          </button>
        </form>

        <p className="auth-security-note">
          Your account and documents are managed locally in this workspace.
        </p>
      </section>
    </main>
  );
}
