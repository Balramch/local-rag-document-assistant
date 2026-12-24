import { useEffect, useState } from "react";
import {
  ArrowLeft,
  LoaderCircle,
  Pencil,
  Plus,
  Save,
  ShieldCheck,
  Trash2,
  UserRound,
  X,
} from "lucide-react";
import { createUser, deleteUser, fetchUsers, updateUser } from "../api";

const EMPTY_FORM = {
  name: "",
  email: "",
  role: "user",
  password: "",
};

export default function UserManagementPage({ currentUser, onBackToChat }) {
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [editingUserId, setEditingUserId] = useState(null);
  const [editorOpen, setEditorOpen] = useState(false);
  const [form, setForm] = useState(EMPTY_FORM);

  async function refreshUsers() {
    setError("");
    try {
      const result = await fetchUsers();
      setUsers(result.users);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    fetchUsers()
      .then((result) => {
        if (active) setUsers(result.users);
      })
      .catch((requestError) => {
        if (active) setError(requestError.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  function startCreate() {
    setEditingUserId(null);
    setEditorOpen(true);
    setForm(EMPTY_FORM);
    setNotice("");
    setError("");
  }

  function startEdit(user) {
    setEditingUserId(user.user_id);
    setEditorOpen(true);
    setForm({
      name: user.name,
      email: user.email,
      role: user.role,
      password: "",
    });
    setNotice("");
    setError("");
  }

  function cancelEdit() {
    setEditingUserId(null);
    setEditorOpen(false);
    setForm(EMPTY_FORM);
  }

  async function handleSave(event) {
    event.preventDefault();
    setSaving(true);
    setError("");
    setNotice("");
    try {
      const payload = {
        name: form.name.trim(),
        email: form.email.trim(),
        role: form.role,
      };
      if (form.password) payload.password = form.password;

      if (editingUserId) {
        await updateUser(editingUserId, payload);
        setNotice("User account updated.");
      } else {
        if (!form.password || form.password.length < 12) {
          setError("New passwords must be at least 12 characters.");
          return;
        }
        await createUser({ ...payload, password: form.password });
        setNotice("User account created.");
      }

      cancelEdit();
      await refreshUsers();
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setSaving(false);
    }
  }

  const editingSelf = editingUserId === currentUser.user_id;

  async function handleDelete(user) {
    if (user.user_id === currentUser.user_id) return;
    const confirmed = window.confirm(
      `Delete ${user.name} (${user.email})?\n\nTheir private chat history and sign-in sessions will also be deleted.`
    );
    if (!confirmed) return;

    setError("");
    setNotice("");
    try {
      await deleteUser(user.user_id);
      setNotice(`${user.name} was deleted.`);
      await refreshUsers();
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  return (
    <section className="user-page user-management-page">
      <header className="user-page-header">
        <div>
          <span className="user-page-eyebrow">ADMINISTRATION</span>
          <h1>Manage users</h1>
          <p>Create accounts, assign roles, and reset passwords.</p>
        </div>
        <button
          className="icon-button user-back-button"
          onClick={onBackToChat}
          type="button"
        >
          <ArrowLeft size={17} />
          <span>Back to chat</span>
        </button>
      </header>

      {error && (
        <div className="user-form-error" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="upload-message-close"
            aria-label="Dismiss error message"
            onClick={() => setError("")}
          >
            <X size={15} />
          </button>
        </div>
      )}
      {notice && (
        <div className="user-form-success" role="status">
          <span>{notice}</span>
          <button
            type="button"
            className="upload-message-close"
            aria-label="Dismiss success message"
            onClick={() => setNotice("")}
          >
            <X size={15} />
          </button>
        </div>
      )}

      <div className="user-management-toolbar">
        <div className="user-management-count">
          <UserRound size={18} />
          <span>{users.length} account{users.length === 1 ? "" : "s"}</span>
        </div>
        <button className="user-primary-action" onClick={startCreate} type="button">
          <Plus size={16} />
          Add user
        </button>
      </div>

      {editorOpen && (
        <form className="user-editor-card" onSubmit={handleSave}>
          <div className="user-editor-heading">
            <div>
              <h2>{editingUserId ? "Edit user" : "Create user"}</h2>
              <p>
                {editingUserId
                  ? "Leave the password blank to keep it unchanged."
                  : "Passwords must be at least 12 characters."}
              </p>
            </div>
            <button
              aria-label="Close user form"
              className="icon-button"
              onClick={cancelEdit}
              type="button"
            >
              <X size={18} />
            </button>
          </div>
          <div className="user-editor-grid">
            <label className="user-form-field">
              <span>Name</span>
              <input
                autoComplete="name"
                maxLength={120}
                onChange={(event) =>
                  setForm((value) => ({ ...value, name: event.target.value }))
                }
                required
                value={form.name}
              />
            </label>
            <label className="user-form-field">
              <span>Email</span>
              <input
                autoComplete="email"
                maxLength={254}
                onChange={(event) =>
                  setForm((value) => ({ ...value, email: event.target.value }))
                }
                required
                type="email"
                value={form.email}
              />
            </label>
            <label className="user-form-field">
              <span>User type</span>
              <select
                onChange={(event) =>
                  setForm((value) => ({ ...value, role: event.target.value }))
                }
                value={form.role}
              >
                <option disabled={editingSelf} value="user">User</option>
                <option value="admin">Administrator</option>
              </select>
            </label>
            <label className="user-form-field">
              <span>
                {editingSelf
                  ? "Password"
                  : editingUserId
                    ? "Reset password (optional)"
                    : "Password"}
              </span>
              <input
                autoComplete="new-password"
                minLength={form.password ? 12 : undefined}
                onChange={(event) =>
                  setForm((value) => ({ ...value, password: event.target.value }))
                }
                placeholder={
                  editingSelf
                    ? "Change your password in Settings"
                    : editingUserId
                      ? "Leave blank to keep current"
                      : "At least 12 characters"
                }
                required={!editingUserId}
                disabled={editingSelf}
                type="password"
                value={form.password}
              />
            </label>
          </div>
          <div className="user-editor-actions">
            <button
              className="user-secondary-action"
              onClick={cancelEdit}
              type="button"
            >
              Cancel
            </button>
            <button className="user-primary-action" disabled={saving} type="submit">
              {saving ? <LoaderCircle className="auth-spinner" size={16} /> : <Save size={16} />}
              {saving ? "Saving..." : "Save user"}
            </button>
          </div>
        </form>
      )}

      <div className="user-table-wrap">
        <table className="user-table">
          <thead>
            <tr>
              <th>Name</th>
              <th>Email</th>
              <th>User type</th>
              <th>Created</th>
              <th><span className="visually-hidden">Actions</span></th>
            </tr>
          </thead>
          <tbody>
            {loading ? (
              <tr><td className="user-table-empty" colSpan="5">Loading accounts...</td></tr>
            ) : users.length === 0 ? (
              <tr><td className="user-table-empty" colSpan="5">No users found.</td></tr>
            ) : (
              users.map((user) => {
                const isCurrentUser = user.user_id === currentUser.user_id;
                return (
                  <tr key={user.user_id}>
                    <td>
                      <span className="user-name-cell">
                        {user.role === "admin" ? <ShieldCheck size={16} /> : <UserRound size={16} />}
                        {user.name}
                        {isCurrentUser && <small>You</small>}
                      </span>
                    </td>
                    <td>{user.email}</td>
                    <td>
                      <span className={`user-role-badge ${user.role}`}>
                        {user.role === "admin" ? "Administrator" : "User"}
                      </span>
                    </td>
                    <td>{new Date(user.created_at).toLocaleDateString()}</td>
                    <td>
                      <div className="user-row-actions">
                        <button
                          aria-label={`Edit ${user.name}`}
                          className="icon-button"
                          onClick={() => startEdit(user)}
                          title="Edit account"
                          type="button"
                        >
                          <Pencil size={15} />
                        </button>
                        <button
                          aria-label={`Delete ${user.name}`}
                          className="icon-button user-delete-action"
                          disabled={isCurrentUser}
                          onClick={() => handleDelete(user)}
                          title={isCurrentUser ? "You cannot delete your own account" : "Delete account"}
                          type="button"
                        >
                          <Trash2 size={15} />
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
