"use client";

import { useTheme } from "next-themes";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import type { Preferences } from "@/lib/validators";
import { api, ApiError, type ConversationSummary } from "@/services/api-client";

// ------------------------------------------------------------------ user + settings

export type AppUser = { id: string; name: string; email: string };
type FullPreferences = Required<Preferences>;

type UserCtx = {
  user: AppUser;
  setUserName: (name: string) => void;
  preferences: FullPreferences;
  updatePreferences: (patch: Partial<FullPreferences>) => Promise<void>;
};

const UserContext = createContext<UserCtx | null>(null);

export function useUser() {
  const ctx = useContext(UserContext);
  if (!ctx) throw new Error("useUser must be used inside <AppProviders>");
  return ctx;
}

// ------------------------------------------------------------------ conversations

type ConversationsCtx = {
  items: ConversationSummary[];
  loading: boolean;
  hasMore: boolean;
  query: string;
  setQuery: (q: string) => void;
  loadMore: () => Promise<void>;
  refresh: () => Promise<void>;
  archived: ConversationSummary[] | null;
  loadArchived: () => Promise<void>;
  rename: (id: string, title: string) => Promise<void>;
  setArchived: (id: string, archived: boolean) => Promise<void>;
  remove: (id: string) => Promise<void>;
};

const ConversationsContext = createContext<ConversationsCtx | null>(null);

export function useConversations() {
  const ctx = useContext(ConversationsContext);
  if (!ctx) throw new Error("useConversations must be used inside <AppProviders>");
  return ctx;
}

/** Tells the sidebar that a conversation was created or updated elsewhere. */
export const CONVERSATIONS_CHANGED = "snaprag:conversations-changed";
export const notifyConversationsChanged = () => window.dispatchEvent(new Event(CONVERSATIONS_CHANGED));

type ListResponse = { conversations: ConversationSummary[]; nextCursor: string | null };

export function AppProviders({
  user: initialUser,
  preferences: initialPreferences,
  theme,
  children,
}: {
  user: AppUser;
  preferences: FullPreferences;
  theme: string;
  children: React.ReactNode;
}) {
  const { setTheme } = useTheme();

  // The saved theme wins on first load of the app shell; later changes go
  // through ThemeToggle / Settings, which save it themselves.
  useEffect(() => {
    if (theme === "light" || theme === "dark" || theme === "system") setTheme(theme);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---- user
  const [user, setUser] = useState(initialUser);
  const [preferences, setPreferences] = useState(initialPreferences);

  const updatePreferences = useCallback(async (patch: Partial<FullPreferences>) => {
    const previous = preferences;
    setPreferences((p) => ({ ...p, ...patch }));
    try {
      await api("/api/settings", { method: "PATCH", json: { preferences: patch } });
    } catch (error) {
      setPreferences(previous);
      toast.error(error instanceof ApiError ? error.message : "Could not save the setting.");
    }
  }, [preferences]);

  const userValue = useMemo<UserCtx>(
    () => ({ user, setUserName: (name) => setUser((u) => ({ ...u, name })), preferences, updatePreferences }),
    [user, preferences, updatePreferences],
  );

  // ---- conversations
  const [items, setItems] = useState<ConversationSummary[]>([]);
  const [cursor, setCursor] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [query, setQueryState] = useState("");
  const [archived, setArchivedList] = useState<ConversationSummary[] | null>(null);
  const requestId = useRef(0);

  const fetchPage = useCallback(async (q: string, after?: string | null) => {
    const params = new URLSearchParams({ limit: "30" });
    if (q) params.set("q", q);
    if (after) params.set("cursor", after);
    return api<ListResponse>(`/api/conversations?${params}`);
  }, []);

  const refresh = useCallback(async () => {
    const id = ++requestId.current;
    try {
      const page = await fetchPage(query);
      if (id !== requestId.current) return;
      setItems(page.conversations);
      setCursor(page.nextCursor);
    } catch (error) {
      if (id === requestId.current && !(error instanceof ApiError && error.status === 401)) {
        toast.error("Could not load your conversations.");
      }
    } finally {
      if (id === requestId.current) setLoading(false);
    }
  }, [fetchPage, query]);

  // Search is debounced; an empty query reloads immediately.
  useEffect(() => {
    const handle = setTimeout(() => void refresh(), query ? 250 : 0);
    return () => clearTimeout(handle);
  }, [refresh, query]);

  useEffect(() => {
    const onChange = () => void refresh();
    window.addEventListener(CONVERSATIONS_CHANGED, onChange);
    return () => window.removeEventListener(CONVERSATIONS_CHANGED, onChange);
  }, [refresh]);

  const loadMore = useCallback(async () => {
    if (!cursor) return;
    const page = await fetchPage(query, cursor);
    setItems((current) => [...current, ...page.conversations]);
    setCursor(page.nextCursor);
  }, [cursor, fetchPage, query]);

  const loadArchived = useCallback(async () => {
    const page = await api<ListResponse>("/api/conversations?archived=true&limit=100");
    setArchivedList(page.conversations);
  }, []);

  const rename = useCallback(async (id: string, title: string) => {
    await api(`/api/conversations/${id}`, { method: "PATCH", json: { title } });
    setItems((c) => c.map((x) => (x.id === id ? { ...x, title } : x)));
    setArchivedList((c) => c && c.map((x) => (x.id === id ? { ...x, title } : x)));
  }, []);

  const setArchived = useCallback(
    async (id: string, value: boolean) => {
      await api(`/api/conversations/${id}`, { method: "PATCH", json: { archived: value } });
      await Promise.all([refresh(), archived !== null || value ? loadArchived() : Promise.resolve()]);
    },
    [archived, loadArchived, refresh],
  );

  const remove = useCallback(async (id: string) => {
    await api(`/api/conversations/${id}`, { method: "DELETE" });
    setItems((c) => c.filter((x) => x.id !== id));
    setArchivedList((c) => c && c.filter((x) => x.id !== id));
  }, []);

  const conversationsValue = useMemo<ConversationsCtx>(
    () => ({
      items,
      loading,
      hasMore: cursor !== null,
      query,
      setQuery: setQueryState,
      loadMore,
      refresh,
      archived,
      loadArchived,
      rename,
      setArchived,
      remove,
    }),
    [items, loading, cursor, query, loadMore, refresh, archived, loadArchived, rename, setArchived, remove],
  );

  return (
    <UserContext.Provider value={userValue}>
      <ConversationsContext.Provider value={conversationsValue}>{children}</ConversationsContext.Provider>
    </UserContext.Provider>
  );
}
