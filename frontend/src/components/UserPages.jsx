import { useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle,
  LoaderCircle,
  Mail,
  Save,
  SlidersHorizontal,
  ShieldCheck,
  UserRound,
  X,
} from "lucide-react";

export function UserPages({
  page,
  user,
  availableModels,
  selectedModel,
  setSelectedModel,
  searchMode,
  setSearchMode,
  rerankingEnabled,
  setRerankingEnabled,
  theme,
  setTheme,
  onBackToChat,
  onOpenProfile,
  onOpenSettings,
  onOpenAdvancedSettings,
  onUpdateProfile,
}) {
  const isProfile = page === "profile";
  const [profile, setProfile] = useState({
    name: user.name,
    email: user.email,
    current_password: "",
    new_password: "",
  });
  const [profileSaving, setProfileSaving] = useState(false);
  const [profileError, setProfileError] = useState("");
  const [profileNotice, setProfileNotice] = useState("");

  async function handleProfileSave(event) {
    event.preventDefault();
    setProfileSaving(true);
    setProfileError("");
    setProfileNotice("");

    const payload = {
      name: profile.name.trim(),
      email: profile.email.trim(),
    };
    if (profile.new_password) {
      payload.current_password = profile.current_password;
      payload.new_password = profile.new_password;
    }

    try {
      const updated = await onUpdateProfile(payload);
      setProfile((value) => ({
        ...value,
        name: updated.name,
        email: updated.email,
        current_password: "",
        new_password: "",
      }));
      setProfileNotice("Account details saved.");
    } catch (error) {
      setProfileError(error.message);
    } finally {
      setProfileSaving(false);
    }
  }

  return (
    <section className="user-page">
      <header className="user-page-header">
        <div>
          <span className="user-page-eyebrow">USER</span>
          <h1>{isProfile ? "Profile details" : "User settings"}</h1>
          <p>
            {isProfile
              ? "View your local workspace account details."
              : "Manage your account details, password, chat preferences, and appearance."}
          </p>
        </div>
        <button
          type="button"
          className="icon-button user-back-button"
          onClick={onBackToChat}
        >
          <ArrowLeft size={17} />
          <span>Back to chat</span>
        </button>
      </header>

      <nav className="user-page-tabs" aria-label="User pages">
        <button
          type="button"
          className={isProfile ? "active" : ""}
          aria-current={isProfile ? "page" : undefined}
          onClick={onOpenProfile}
        >
          <UserRound size={16} />
          Profile
        </button>
        <button
          type="button"
          className={!isProfile ? "active" : ""}
          aria-current={!isProfile ? "page" : undefined}
          onClick={onOpenSettings}
        >
          <SlidersHorizontal size={16} />
          Settings
        </button>
      </nav>

      {isProfile ? (
        <div className="user-page-content">
          <article className="user-profile-card">
            <div className="user-profile-avatar">
              <UserRound size={30} />
            </div>
            <div className="user-profile-summary">
              <h2>{user.name}</h2>
              <p>{user.email}</p>
            </div>
            <span className={`user-account-badge ${user.role}`}>
              {user.role === "admin" ? "Administrator" : "User"}
            </span>
          </article>

          <section className="user-detail-section">
            <h2>Account information</h2>
            <div className="user-detail-grid">
              <article className="user-detail-card">
                <UserRound size={18} />
                <span>Display name</span>
                <strong>{user.name}</strong>
              </article>
              <article className="user-detail-card">
                <Mail size={18} />
                <span>Email address</span>
                <strong>{user.email}</strong>
              </article>
              <article className="user-detail-card">
                <ShieldCheck size={18} />
                <span>Account type</span>
                <strong>{user.role === "admin" ? "Administrator" : "User"}</strong>
              </article>
            </div>
          </section>

          <button
            type="button"
            className="user-primary-action"
            onClick={onOpenSettings}
          >
            Manage user settings
          </button>
        </div>
      ) : (
        <div className="user-page-content">
          <section className="user-detail-section">
            <h2>Account and security</h2>
            <p className="user-section-description">
              Update your name and email, or choose a new password.
            </p>
            {profileError && (
              <div className="user-form-error" role="alert">
                <AlertCircle size={16} />
                <span>{profileError}</span>
                <button
                  type="button"
                  className="upload-message-close"
                  aria-label="Dismiss error message"
                  onClick={() => setProfileError("")}
                >
                  <X size={15} />
                </button>
              </div>
            )}
            {profileNotice && (
              <div className="user-form-success" role="status">
                <CheckCircle size={16} />
                <span>{profileNotice}</span>
                <button
                  type="button"
                  className="upload-message-close"
                  aria-label="Dismiss success message"
                  onClick={() => setProfileNotice("")}
                >
                  <X size={15} />
                </button>
              </div>
            )}
            <form className="user-editor-card profile-editor" onSubmit={handleProfileSave}>
              <div className="user-editor-grid">
                <label className="user-form-field">
                  <span>Name</span>
                  <input
                    autoComplete="name"
                    maxLength={120}
                    onChange={(event) =>
                      setProfile((value) => ({ ...value, name: event.target.value }))
                    }
                    required
                    value={profile.name}
                  />
                </label>
                <label className="user-form-field">
                  <span>Email</span>
                  <input
                    autoComplete="email"
                    maxLength={254}
                    onChange={(event) =>
                      setProfile((value) => ({ ...value, email: event.target.value }))
                    }
                    required
                    type="email"
                    value={profile.email}
                  />
                </label>
                <label className="user-form-field">
                  <span>Current password</span>
                  <input
                    autoComplete="current-password"
                    onChange={(event) =>
                      setProfile((value) => ({
                        ...value,
                        current_password: event.target.value,
                      }))
                    }
                    placeholder="Required to change password"
                    type="password"
                    value={profile.current_password}
                  />
                </label>
                <label className="user-form-field">
                  <span>New password</span>
                  <input
                    autoComplete="new-password"
                    minLength={profile.new_password ? 12 : undefined}
                    onChange={(event) =>
                      setProfile((value) => ({
                        ...value,
                        new_password: event.target.value,
                      }))
                    }
                    placeholder="Leave blank to keep current"
                    type="password"
                    value={profile.new_password}
                  />
                </label>
              </div>
              <div className="user-editor-actions">
                <button className="user-primary-action" disabled={profileSaving} type="submit">
                  {profileSaving ? (
                    <LoaderCircle className="auth-spinner" size={16} />
                  ) : (
                    <Save size={16} />
                  )}
                  {profileSaving ? "Saving..." : "Save account"}
                </button>
              </div>
            </form>
          </section>

          <section className="user-detail-section">
            <h2>Appearance</h2>
            <p className="user-section-description">
              Choose a dark, colorful, or light theme for this browser.
            </p>
            <div className="user-settings-card">
              <label className="user-setting-row" htmlFor="theme-select">
                <span>
                  <strong>Theme</strong>
                  <small>
                    Color uses a blue accent; dark and light use neutral gray.
                  </small>
                </span>
                <select
                  id="theme-select"
                  className="form-input user-setting-control"
                  value={theme}
                  onChange={(event) => setTheme(event.target.value)}
                >
                  <option value="dark">Dark</option>
                  <option value="color">Color</option>
                  <option value="light">Light</option>
                </select>
              </label>
            </div>
          </section>

          <section className="user-detail-section">
            <h2>Chat preferences</h2>
            <p className="user-section-description">
              These preferences are used for new questions in this workspace.
            </p>
            <div className="user-settings-card">
              <label className="user-setting-row">
                <span>
                  <strong>Default model</strong>
                  <small>Select the model used for chat responses.</small>
                </span>
                <select
                  className="form-input user-setting-control"
                  value={selectedModel}
                  onChange={(event) => setSelectedModel(event.target.value)}
                  disabled={availableModels.length === 0}
                >
                  {availableModels.length === 0 ? (
                    <option value="">No models available</option>
                  ) : (
                    availableModels.map((model) => (
                      <option key={model.name} value={model.name}>
                        {model.name}
                      </option>
                    ))
                  )}
                </select>
              </label>

              <label className="user-setting-row">
                <span>
                  <strong>Default retrieval mode</strong>
                  <small>Choose how documents are retrieved for questions.</small>
                </span>
                <select
                  className="form-input user-setting-control"
                  value={searchMode}
                  onChange={(event) => setSearchMode(event.target.value)}
                >
                  <option value="mmr">MMR</option>
                  <option value="similarity">Similarity</option>
                </select>
              </label>

              <label className="user-setting-row">
                <span>
                  <strong>Rerank retrieved documents</strong>
                  <small>Improve relevance ordering before generating answers.</small>
                </span>
                <input
                  type="checkbox"
                  checked={rerankingEnabled}
                  onChange={(event) =>
                    setRerankingEnabled(event.target.checked)
                  }
                />
              </label>
            </div>
          </section>

          <section className="user-detail-section user-advanced-settings">
            <div>
              <h2>Advanced RAG settings</h2>
              <p className="user-section-description">
                Configure retrieval depth, agent mode, and generation options.
              </p>
            </div>
            <button
              type="button"
              className="user-secondary-action"
              onClick={onOpenAdvancedSettings}
            >
              <SlidersHorizontal size={16} />
              Open RAG configuration
            </button>
          </section>
        </div>
      )}
    </section>
  );
}

export default UserPages;
