import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { apiClient } from "../api/client";
import {
  ChatMessageRecord,
  ChatSessionSummary,
  LyricsChatMatchedTrack,
  LyricsChatMessage,
  LyricsChatResponse,
} from "../types";

export interface ChatTurnUI {
  id: string;
  role: "user" | "assistant";
  content: string;
  queryText?: string;
  matchedTracks?: LyricsChatMatchedTrack[];
  matchedTrackIds?: number[];
  detectedFilters?: Record<string, unknown>;
  retrievalSteps?: string[];
  usedBackend?: string;
  usedModel?: string;
  latencyMs?: number;
  truncated?: boolean;
  isStreaming?: boolean;
  liveStatus?: string;
  liveReasoning?: string;
  liveReasoningModel?: string;
}

export const INITIAL_WELCOME_TURN: ChatTurnUI = {
  id: "welcome",
  role: "assistant",
  content:
    "Hola. Soy el **Agente Musicólogo IA** de tu colección. Combino búsqueda semántica en estrofas (**E5 768D**), **CLAP centrado 512D**, descriptores acústicos/DSP, **Last.fm/Plex** y re-ranking neuronal para responder preguntas sobre letras, atmósferas y hábitos de escucha.",
};

function messageRecordToTurn(m: ChatMessageRecord): ChatTurnUI {
  return {
    id: m.id,
    role: m.role,
    content: m.content,
    queryText: m.query_text || undefined,
    matchedTracks: m.matched_tracks || [],
    matchedTrackIds: m.matched_track_ids || [],
    detectedFilters: m.detected_filters || {},
    retrievalSteps: m.retrieval_steps || [],
    usedBackend: m.used_backend || undefined,
    usedModel: m.used_model || undefined,
    latencyMs: m.latency_ms || undefined,
    truncated: Boolean(m.truncated),
    liveReasoning: m.reasoning || undefined,
  };
}

export interface SendChatOptions {
  query: string;
  backend: "auto" | "ollama";
  modelName: string | null;
  topK?: number;
  macroThemeId?: number | null;
  topicId?: number | null;
}

export interface ChatContextValue {
  sessions: ChatSessionSummary[];
  sessionsLoading: boolean;
  sessionSearch: string;
  setSessionSearch: (q: string) => void;
  activeSessionId: string | null;
  chatTurns: ChatTurnUI[];
  chatLoading: boolean;
  followupPrompts: string[];
  followupLoading: boolean;
  hasUnreadChatResponse: boolean;
  setIsLyricsTabVisible: (visible: boolean) => void;
  refreshSessions: (qOverride?: string) => Promise<void>;
  selectSession: (sessionId: string) => Promise<void>;
  startNewSession: () => void;
  renameSession: (sessionId: string, title: string) => Promise<void>;
  togglePinSession: (sessionId: string, pinned: boolean) => Promise<void>;
  removeSession: (sessionId: string) => Promise<void>;
  pruneOldSessions: (days?: number) => Promise<number>;
  sendChatMessage: (opts: SendChatOptions) => Promise<void>;
  stopChatStream: () => void;
  updateTrackRatingInTurns: (trackId: number, newRating: number) => void;
}

const ChatContext = createContext<ChatContextValue | null>(null);

export function useChatContext(): ChatContextValue {
  const ctx = useContext(ChatContext);
  if (!ctx) {
    throw new Error("useChatContext debe utilizarse dentro de <ChatProvider>.");
  }
  return ctx;
}

export const ChatProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState<boolean>(false);
  const [sessionSearch, setSessionSearch] = useState<string>("");
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [chatTurns, setChatTurns] = useState<ChatTurnUI[]>([INITIAL_WELCOME_TURN]);
  const [chatLoading, setChatLoading] = useState<boolean>(false);
  const [followupPrompts, setFollowupPrompts] = useState<string[]>([]);
  const [followupLoading, setFollowupLoading] = useState<boolean>(false);
  const [hasUnreadChatResponse, setHasUnreadChatResponse] = useState<boolean>(false);

  const isLyricsVisibleRef = useRef<boolean>(true);
  const abortRef = useRef<AbortController | null>(null);
  const followupReqIdRef = useRef<number>(0);
  const chatRafRef = useRef<number | null>(null);
  const reasoningRafRef = useRef<number | null>(null);
  const sessionsReqIdRef = useRef<number>(0);
  const activeSessionIdRef = useRef<string | null>(null);
  activeSessionIdRef.current = activeSessionId;
  const chatTurnsRef = useRef<ChatTurnUI[]>(chatTurns);
  chatTurnsRef.current = chatTurns;

  const setIsLyricsTabVisible = useCallback((visible: boolean) => {
    isLyricsVisibleRef.current = visible;
    if (visible) {
      setHasUnreadChatResponse(false);
    }
  }, []);

  const refreshSessions = useCallback(async (qOverride?: string) => {
    const reqId = ++sessionsReqIdRef.current;
    setSessionsLoading(true);
    try {
      const res = await apiClient.listChatSessions(60, qOverride ?? sessionSearch);
      if (reqId === sessionsReqIdRef.current) {
        setSessions(res.sessions || []);
      }
    } catch {
      // mantener estado previo si falla red momentáneamente
    } finally {
      if (reqId === sessionsReqIdRef.current) {
        setSessionsLoading(false);
      }
    }
  }, [sessionSearch]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void refreshSessions(sessionSearch);
    }, 180);
    return () => window.clearTimeout(timer);
  }, [sessionSearch]); // eslint-disable-line react-hooks/exhaustive-deps

  const stopChatStream = useCallback(() => {
    followupReqIdRef.current += 1;
    if (chatRafRef.current !== null) {
      window.cancelAnimationFrame(chatRafRef.current);
      chatRafRef.current = null;
    }
    if (reasoningRafRef.current !== null) {
      window.cancelAnimationFrame(reasoningRafRef.current);
      reasoningRafRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setChatLoading(false);
    setFollowupLoading(false);
    setChatTurns((prev) =>
      prev.map((t) =>
        t.isStreaming
          ? {
              ...t,
              isStreaming: false,
              liveStatus: undefined,
              liveReasoning: undefined,
              truncated: true,
            }
          : t
      )
    );
  }, []);

  const startNewSession = useCallback(() => {
    stopChatStream();
    setActiveSessionId(null);
    setChatTurns([INITIAL_WELCOME_TURN]);
    setFollowupPrompts([]);
    setFollowupLoading(false);
    setHasUnreadChatResponse(false);
  }, [stopChatStream]);

  const selectSession = useCallback(
    async (sessionId: string) => {
      stopChatStream();
      try {
        const detail = await apiClient.getChatSession(sessionId);
        setActiveSessionId(detail.id);
        const loadedTurns = (detail.messages || []).map(messageRecordToTurn);
        setChatTurns(loadedTurns.length > 0 ? loadedTurns : [INITIAL_WELCOME_TURN]);
        setFollowupPrompts([]);
        setHasUnreadChatResponse(false);
      } catch {
        // ignorar si ya no existe
      }
    },
    [stopChatStream]
  );

  const renameSession = useCallback(async (sessionId: string, title: string) => {
    const trimmed = title.trim();
    if (!trimmed) return;
    const updated = await apiClient.updateChatSession(sessionId, { title: trimmed });
    setSessions((prev) => prev.map((s) => (s.id === sessionId ? updated : s)));
  }, []);

  const togglePinSession = useCallback(async (sessionId: string, pinned: boolean) => {
    const updated = await apiClient.updateChatSession(sessionId, { pinned });
    setSessions((prev) => {
      const next = prev.map((s) => (s.id === sessionId ? updated : s));
      return next.sort((a, b) => {
        if (a.pinned !== b.pinned) return a.pinned ? -1 : 1;
        return b.updated_at.localeCompare(a.updated_at);
      });
    });
  }, []);

  const removeSession = useCallback(async (sessionId: string) => {
    await apiClient.deleteChatSession(sessionId);
    setSessions((prev) => prev.filter((s) => s.id !== sessionId));
    if (activeSessionIdRef.current === sessionId) {
      setActiveSessionId(null);
      setChatTurns([INITIAL_WELCOME_TURN]);
      setFollowupPrompts([]);
    }
  }, []);

  const pruneOldSessions = useCallback(
    async (days: number = 30) => {
      const res = await apiClient.pruneChatSessions(days);
      await refreshSessions();
      return res.deleted_count;
    },
    [refreshSessions]
  );

  const updateTrackRatingInTurns = useCallback((trackId: number, newRating: number) => {
    setChatTurns((prev) =>
      prev.map((t) =>
        t.matchedTracks
          ? {
              ...t,
              matchedTracks: t.matchedTracks.map((mt) =>
                mt.id === trackId ? { ...mt, user_rating: newRating } : mt
              ),
            }
          : t
      )
    );
  }, []);

  const sendChatMessage = useCallback(
    async (opts: SendChatOptions) => {
      const q = opts.query.trim();
      if (!q) return;

      if (chatRafRef.current !== null) {
        window.cancelAnimationFrame(chatRafRef.current);
        chatRafRef.current = null;
      }
      if (reasoningRafRef.current !== null) {
        window.cancelAnimationFrame(reasoningRafRef.current);
        reasoningRafRef.current = null;
      }
      if (abortRef.current) {
        abortRef.current.abort();
        abortRef.current = null;
      }

      const abortController = new AbortController();
      abortRef.current = abortController;
      const reqId = ++followupReqIdRef.current;

      setFollowupPrompts([]);
      setFollowupLoading(false);

      const userMsg: ChatTurnUI = {
        id: `u-${Date.now()}`,
        role: "user",
        content: q,
      };
      const assistantId = `a-${Date.now()}`;
      const baseTurns = chatTurnsRef.current.map((t) => (t.isStreaming ? { ...t, isStreaming: false, liveStatus: undefined, liveReasoning: undefined, truncated: true } : t));
      const nextTurns = [...baseTurns, userMsg];

      setChatTurns([
        ...nextTurns,
        {
          id: assistantId,
          role: "assistant",
          content: "",
          queryText: q,
          isStreaming: true,
          liveStatus: "Conectando con el agente y preparando índice neuronal...",
        },
      ]);
      setChatLoading(true);

      let pendingDelta = "";
      let pendingReasoning = "";
      let pendingReasoningModel = "";
      let chatRes: LyricsChatResponse | null = null;

      const flushDelta = () => {
        chatRafRef.current = null;
        if (abortController.signal.aborted || !pendingDelta) return;
        const step = Math.max(2, Math.min(pendingDelta.length, Math.ceil(pendingDelta.length / 5)));
        const chunk = pendingDelta.slice(0, step);
        pendingDelta = pendingDelta.slice(step);
        setChatTurns((prev) =>
          prev.map((t) => (t.id === assistantId ? { ...t, content: t.content + chunk } : t))
        );
        if (pendingDelta.length > 0 && !abortController.signal.aborted) {
          chatRafRef.current = window.requestAnimationFrame(flushDelta);
        }
      };

      const flushReasoning = () => {
        reasoningRafRef.current = null;
        if (abortController.signal.aborted || !pendingReasoning) return;
        const step = Math.max(
          2,
          Math.min(pendingReasoning.length, Math.ceil(pendingReasoning.length / 5))
        );
        const chunk = pendingReasoning.slice(0, step).replace(/[\r\n]+/g, " ");
        pendingReasoning = pendingReasoning.slice(step);
        setChatTurns((prev) =>
          prev.map((t) => {
            if (t.id !== assistantId) return t;
            const prevText = t.liveReasoning || "";
            const nextChunk = prevText ? chunk : chunk.trimStart();
            if (!prevText && !nextChunk) return t;
            return {
              ...t,
              liveReasoning: prevText + nextChunk,
              liveReasoningModel: pendingReasoningModel || t.liveReasoningModel,
            };
          })
        );
        if (pendingReasoning.length > 0 && !abortController.signal.aborted) {
          reasoningRafRef.current = window.requestAnimationFrame(flushReasoning);
        }
      };

      try {
        const historyPayload: LyricsChatMessage[] = nextTurns
          .filter((t) => t.id !== "welcome")
          .slice(-10)
          .map((t) => ({ role: t.role, content: t.content }));

        const res = await apiClient.streamLyricsChat(
          {
            query: q,
            history: historyPayload,
            backend: opts.backend,
            model_name: opts.modelName,
            top_k: opts.topK ?? 40,
            macro_theme_id: opts.macroThemeId ?? null,
            topic_id: opts.topicId ?? null,
            session_id: activeSessionIdRef.current,
            persist_session: true,
          },
          {
            signal: abortController.signal,
            onSession: (s) => {
              if (abortController.signal.aborted) return;
              setActiveSessionId(s.session_id);
              void refreshSessions();
            },
            onStatus: (detail) => {
              if (abortController.signal.aborted) return;
              if (reasoningRafRef.current !== null) {
                window.cancelAnimationFrame(reasoningRafRef.current);
                reasoningRafRef.current = null;
              }
              pendingReasoning = "";
              setChatTurns((prev) =>
                prev.map((t) =>
                  t.id === assistantId
                    ? {
                        ...t,
                        liveStatus: detail,
                        liveReasoning: undefined,
                        liveReasoningModel: undefined,
                      }
                    : t
                )
              );
            },
            onResetDelta: () => {
              if (abortController.signal.aborted) return;
              if (chatRafRef.current !== null) {
                window.cancelAnimationFrame(chatRafRef.current);
                chatRafRef.current = null;
              }
              pendingDelta = "";
              setChatTurns((prev) =>
                prev.map((t) => (t.id === assistantId ? { ...t, content: "" } : t))
              );
            },
            onReasoningDelta: (delta, model) => {
              if (abortController.signal.aborted) return;
              if (model) pendingReasoningModel = model;
              pendingReasoning += delta;
              if (reasoningRafRef.current === null) {
                reasoningRafRef.current = window.requestAnimationFrame(flushReasoning);
              }
            },
            onMeta: (meta) => {
              if (abortController.signal.aborted) return;
              setChatTurns((prev) =>
                prev.map((t) =>
                  t.id === assistantId
                    ? {
                        ...t,
                        matchedTracks: meta.matched_tracks,
                        matchedTrackIds: meta.matched_track_ids,
                        detectedFilters: meta.detected_filters,
                        retrievalSteps: meta.retrieval_steps,
                        usedBackend: meta.used_backend,
                        usedModel: meta.used_model,
                      }
                    : t
                )
              );
            },
            onDelta: (delta) => {
              if (abortController.signal.aborted) return;
              pendingDelta += delta;
              if (chatRafRef.current === null) {
                chatRafRef.current = window.requestAnimationFrame(flushDelta);
              }
            },
          }
        );

        if (chatRafRef.current !== null) {
          window.cancelAnimationFrame(chatRafRef.current);
          chatRafRef.current = null;
        }
        if (reasoningRafRef.current !== null) {
          window.cancelAnimationFrame(reasoningRafRef.current);
          reasoningRafRef.current = null;
        }

        if (abortController.signal.aborted) return;
        chatRes = res;

        setChatTurns((prev) =>
          prev.map((t) =>
            t.id === assistantId
              ? {
                  ...t,
                  content: res.answer,
                  matchedTracks: res.matched_tracks,
                  matchedTrackIds: res.matched_track_ids,
                  detectedFilters: res.detected_filters,
                  retrievalSteps: res.retrieval_steps,
                  usedBackend: res.used_backend,
                  usedModel: res.used_model,
                  latencyMs: res.latency_ms,
                  truncated: res.truncated,
                  isStreaming: false,
                  liveStatus: undefined,
                  liveReasoning: undefined,
                }
              : t
          )
        );

        if (!isLyricsVisibleRef.current) {
          setHasUnreadChatResponse(true);
        }
        void refreshSessions();
      } catch (err: unknown) {
        if (abortController.signal.aborted) return;
        const message = err instanceof Error ? err.message : "Error consultando al Chatbot IA.";
        setChatTurns((prev) =>
          prev.map((t) =>
            t.id === assistantId
              ? {
                  ...t,
                  content: t.content || `⚠️ ${message}`,
                  isStreaming: false,
                  liveStatus: undefined,
                  liveReasoning: undefined,
                }
              : t
          )
        );
      } finally {
        if (abortRef.current === abortController) {
          abortRef.current = null;
          setChatLoading(false);
        }
      }

      if (chatRes && !abortController.signal.aborted && reqId === followupReqIdRef.current) {
        setFollowupLoading(true);
        try {
          const fu = await apiClient.generateLyricsChatFollowups({
            query: q,
            answer: chatRes.answer,
            matched_tracks: chatRes.matched_tracks || [],
            detected_filters: chatRes.detected_filters || {},
            retrieval_steps: chatRes.retrieval_steps || [],
            backend: opts.backend,
            model_name: opts.modelName,
          });
          if (reqId === followupReqIdRef.current) {
            setFollowupPrompts(fu.questions || []);
          }
        } catch {
          // followups opcionales
        } finally {
          if (reqId === followupReqIdRef.current) {
            setFollowupLoading(false);
          }
        }
      }
    },
    [refreshSessions]
  );

  const value = useMemo<ChatContextValue>(
    () => ({
      sessions,
      sessionsLoading,
      sessionSearch,
      setSessionSearch,
      activeSessionId,
      chatTurns,
      chatLoading,
      followupPrompts,
      followupLoading,
      hasUnreadChatResponse,
      setIsLyricsTabVisible,
      refreshSessions,
      selectSession,
      startNewSession,
      renameSession,
      togglePinSession,
      removeSession,
      pruneOldSessions,
      sendChatMessage,
      stopChatStream,
      updateTrackRatingInTurns,
    }),
    [
      sessions,
      sessionsLoading,
      sessionSearch,
      activeSessionId,
      chatTurns,
      chatLoading,
      followupPrompts,
      followupLoading,
      hasUnreadChatResponse,
      setIsLyricsTabVisible,
      refreshSessions,
      selectSession,
      startNewSession,
      renameSession,
      togglePinSession,
      removeSession,
      pruneOldSessions,
      sendChatMessage,
      stopChatStream,
      updateTrackRatingInTurns,
    ]
  );

  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>;
};
