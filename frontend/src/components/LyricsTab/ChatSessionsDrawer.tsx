import React, { useMemo, useState } from "react";
import {
  Check,
  Edit3,
  History,
  Pin,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import { useChatContext } from "../../context/ChatContext";
import { ChatSessionSummary } from "../../types";
import "./ChatSessionsDrawer.css";

interface ChatSessionsDrawerProps {
  open: boolean;
  onClose: () => void;
}

function groupSessions(sessions: ChatSessionSummary[]) {
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const weekAgo = startOfToday - 6 * 86400_000;

  const pinned: ChatSessionSummary[] = [];
  const today: ChatSessionSummary[] = [];
  const week: ChatSessionSummary[] = [];
  const older: ChatSessionSummary[] = [];

  for (const s of sessions) {
    if (s.pinned) {
      pinned.push(s);
      continue;
    }
    const ts = Date.parse(s.updated_at || s.created_at || "") || 0;
    if (ts >= startOfToday) {
      today.push(s);
    } else if (ts >= weekAgo) {
      week.push(s);
    } else {
      older.push(s);
    }
  }
  return [
    { label: "Fijados", items: pinned },
    { label: "Hoy", items: today },
    { label: "Esta semana", items: week },
    { label: "Anteriores", items: older },
  ].filter((g) => g.items.length > 0);
}

export const ChatSessionsDrawer: React.FC<ChatSessionsDrawerProps> = ({ open, onClose }) => {
  const {
    sessions,
    sessionsLoading,
    sessionSearch,
    setSessionSearch,
    activeSessionId,
    selectSession,
    startNewSession,
    renameSession,
    togglePinSession,
    removeSession,
    pruneOldSessions,
  } = useChatContext();

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState<string>("");
  const [pruneNote, setPruneNote] = useState<string | null>(null);

  const groups = useMemo(() => groupSessions(sessions), [sessions]);

  if (!open) return null;

  const handleSaveRename = async (id: string) => {
    const trimmed = editingTitle.trim();
    if (trimmed) {
      await renameSession(id, trimmed);
    }
    setEditingId(null);
    setEditingTitle("");
  };

  const handlePrune = async () => {
    const deleted = await pruneOldSessions(30);
    setPruneNote(
      deleted > 0
        ? `Eliminadas ${deleted} sesiones antiguas.`
        : "Sin sesiones no fijadas >30 días."
    );
    window.setTimeout(() => setPruneNote(null), 3500);
  };

  return (
    <div className="chat-sessions-drawer" role="region" aria-label="Historial de conversaciones">
      <div className="csd-head">
        <div className="csd-title">
          <History size={14} />
          <span>Historial ({sessions.length})</span>
        </div>
        <div className="csd-head-actions">
          <button
            type="button"
            className="csd-btn primary"
            onClick={() => {
              startNewSession();
              onClose();
            }}
            title="Iniciar una nueva conversación"
          >
            <Plus size={13} />
            <span>Nuevo chat</span>
          </button>
          <button
            type="button"
            className="csd-icon-btn"
            onClick={onClose}
            aria-label="Cerrar historial"
          >
            <X size={14} />
          </button>
        </div>
      </div>

      <div className="csd-search-wrap">
        <Search size={13} />
        <input
          type="text"
          value={sessionSearch}
          onChange={(e) => setSessionSearch(e.target.value)}
          placeholder="Buscar en títulos o mensajes..."
          aria-label="Buscar conversaciones"
        />
        {sessionSearch && (
          <button
            type="button"
            className="csd-icon-btn"
            onClick={() => setSessionSearch("")}
            aria-label="Limpiar búsqueda"
          >
            <X size={12} />
          </button>
        )}
      </div>

      <div className="csd-list">
        {sessionsLoading && sessions.length === 0 ? (
          <div className="csd-empty">Cargando conversaciones...</div>
        ) : groups.length === 0 ? (
          <div className="csd-empty">No hay conversaciones guardadas todavía.</div>
        ) : (
          groups.map((grp) => (
            <div key={grp.label} className="csd-group">
              <div className="csd-group-label">{grp.label}</div>
              {grp.items.map((s) => {
                const isActive = s.id === activeSessionId;
                const isEditing = editingId === s.id;
                return (
                  <div
                    key={s.id}
                    className={`csd-item ${isActive ? "is-active" : ""}`}
                  >
                    {isEditing ? (
                      <div className="csd-edit-row">
                        <input
                          type="text"
                          value={editingTitle}
                          autoFocus
                          onChange={(e) => setEditingTitle(e.target.value)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") void handleSaveRename(s.id);
                            if (e.key === "Escape") {
                              setEditingId(null);
                              setEditingTitle("");
                            }
                          }}
                        />
                        <button
                          type="button"
                          className="csd-icon-btn"
                          onClick={() => void handleSaveRename(s.id)}
                          aria-label="Guardar título"
                        >
                          <Check size={12} />
                        </button>
                      </div>
                    ) : (
                      <>
                        <button
                          type="button"
                          className="csd-item-main"
                          onClick={() => {
                            void selectSession(s.id);
                            onClose();
                          }}
                        >
                          <span className="csd-item-title">
                            {s.pinned && <Pin size={11} className="csd-pin-ic" />}
                            {s.title}
                          </span>
                          <span className="csd-item-meta">
                            {s.turn_count} turnos
                            {s.last_model ? ` · ${s.last_model.split("/").pop()}` : ""}
                          </span>
                        </button>
                        <div className="csd-item-actions">
                          <button
                            type="button"
                            className={`csd-icon-btn ${s.pinned ? "is-pinned" : ""}`}
                            onClick={() => void togglePinSession(s.id, !s.pinned)}
                            title={s.pinned ? "Desfijar" : "Fijar"}
                            aria-label={s.pinned ? "Desfijar conversación" : "Fijar conversación"}
                          >
                            <Pin size={12} />
                          </button>
                          <button
                            type="button"
                            className="csd-icon-btn"
                            onClick={() => {
                              setEditingId(s.id);
                              setEditingTitle(s.title);
                            }}
                            title="Renombrar"
                            aria-label="Renombrar conversación"
                          >
                            <Edit3 size={12} />
                          </button>
                          <button
                            type="button"
                            className="csd-icon-btn danger"
                            onClick={() => void removeSession(s.id)}
                            title="Eliminar"
                            aria-label="Eliminar conversación"
                          >
                            <Trash2 size={12} />
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                );
              })}
            </div>
          ))
        )}
      </div>

      <div className="csd-foot">
        <button
          type="button"
          className="csd-btn subtle"
          onClick={() => void handlePrune()}
          title="Eliminar sesiones no fijadas con más de 30 días de antigüedad"
        >
          <Trash2 size={12} />
          <span>Limpiar &gt;30 días</span>
        </button>
        {pruneNote && <span className="csd-note">{pruneNote}</span>}
      </div>
    </div>
  );
};
