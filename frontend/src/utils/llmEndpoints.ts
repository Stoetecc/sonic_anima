export interface LlmEndpointPreset {
  label: string;
  url: string;
  builtin?: boolean;
}

export interface LlmServerHostContext {
  backendHostIp?: string | null;
  backendHostname?: string | null;
  extraEndpoints?: Array<{ label: string; url: string }> | null;
}

const STORAGE_KEY = "sonic_anima_saved_llm_endpoints";

function resolveEffectiveBackendIp(ctx?: LlmServerHostContext): string {
  return (ctx?.backendHostIp || "").trim();
}

function extractLastOctet(ip: string): string {
  const parts = (ip || "").trim().split(".");
  if (parts.length === 4 && /^\d{1,3}$/.test(parts[3])) {
    return parts[3];
  }
  return "";
}

export function getDefaultLlmEndpoints(ctx?: LlmServerHostContext): LlmEndpointPreset[] {
  const effectiveIp = resolveEffectiveBackendIp(ctx);
  const lastOctet = extractLastOctet(effectiveIp);
  const defaults: LlmEndpointPreset[] = [
    {
      label: lastOctet ? `LM Studio · Local (.${lastOctet})` : "LM Studio · Local (:1234)",
      url: "http://localhost:1234/v1",
      builtin: true,
    },
    {
      label: "Ollama · Local (:11434)",
      url: "http://localhost:11434/v1",
      builtin: true,
    },
  ];
  const extra = ctx?.extraEndpoints;
  if (Array.isArray(extra)) {
    for (const entry of extra) {
      if (!entry || typeof entry.url !== "string") continue;
      const normUrl = normalizeLlmEndpointUrl(entry.url);
      if (!normUrl) continue;
      if (defaults.some((d) => isSameLlmEndpoint(d.url, normUrl))) continue;
      const label =
        typeof entry.label === "string" && entry.label.trim()
          ? entry.label.trim()
          : formatLlmEndpointBadge(normUrl, ctx);
      defaults.push({ label, url: normUrl, builtin: true });
    }
  }
  return defaults;
}

export const DEFAULT_LLM_ENDPOINTS: LlmEndpointPreset[] = getDefaultLlmEndpoints();

export function normalizeLlmEndpointUrl(rawUrl: string): string {
  let raw = (rawUrl || "").trim().replace(/\/+$/, "");
  if (!raw) return "";
  if (!/^https?:\/\//i.test(raw)) {
    raw = `http://${raw}`;
  }
  try {
    const parsed = new URL(raw);
    let path = parsed.pathname.replace(/\/+$/, "");
    if (parsed.port === "1234" && !path) {
      path = "/v1";
    }
    return `${parsed.protocol}//${parsed.host}${path}`;
  } catch {
    return raw;
  }
}

export function isLoopbackLlmHost(hostname: string): boolean {
  const h = (hostname || "").trim().toLowerCase();
  return h === "localhost" || h === "127.0.0.1" || h === "::1" || h === "[::1]";
}

export function isSameLlmEndpoint(a?: string | null, b?: string | null): boolean {
  const na = normalizeLlmEndpointUrl(a || "");
  const nb = normalizeLlmEndpointUrl(b || "");
  if (!na || !nb) return false;
  try {
    const ua = new URL(na);
    const ub = new URL(nb);
    const ha = isLoopbackLlmHost(ua.hostname) ? "127.0.0.1" : ua.hostname.toLowerCase();
    const hb = isLoopbackLlmHost(ub.hostname) ? "127.0.0.1" : ub.hostname.toLowerCase();
    return (
      ua.protocol === ub.protocol &&
      ha === hb &&
      ua.port === ub.port &&
      ua.pathname.replace(/\/+$/, "") === ub.pathname.replace(/\/+$/, "")
    );
  } catch {
    return na.toLowerCase() === nb.toLowerCase();
  }
}

export function formatLlmEndpointBadge(
  url?: string | null,
  ctx?: LlmServerHostContext
): string {
  const effectiveIp = resolveEffectiveBackendIp(ctx);
  const lastOctet = extractLastOctet(effectiveIp);
  const localTag = lastOctet ? `Local (.${lastOctet})` : "Local";

  const norm = normalizeLlmEndpointUrl(url || "");
  if (!norm) return `${localTag} :1234`;
  try {
    const parsed = new URL(norm);
    const portSuffix = parsed.port ? `:${parsed.port}` : "";
    if (isLoopbackLlmHost(parsed.hostname)) {
      return `${localTag} ${portSuffix || parsed.hostname}`;
    }
    return `LAN ${parsed.hostname}${portSuffix}`;
  } catch {
    return norm;
  }
}

export function loadSavedLlmEndpoints(ctx?: LlmServerHostContext): LlmEndpointPreset[] {
  const merged: LlmEndpointPreset[] = getDefaultLlmEndpoints(ctx).map((item) => ({ ...item }));
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return merged;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return merged;
    for (const entry of parsed) {
      if (!entry || typeof entry.url !== "string") continue;
      const normUrl = normalizeLlmEndpointUrl(entry.url);
      if (!normUrl) continue;
      if (merged.some((m) => isSameLlmEndpoint(m.url, normUrl))) continue;
      const label =
        typeof entry.label === "string" && entry.label.trim()
          ? entry.label.trim()
          : formatLlmEndpointBadge(normUrl, ctx);
      merged.push({ label, url: normUrl, builtin: false });
    }
  } catch {
    // Ignorar errores de almacenamiento local
  }
  return merged;
}

function persistCustomLlmEndpoints(list: LlmEndpointPreset[]): void {
  try {
    const custom = list
      .filter((item) => !item.builtin)
      .map((item) => ({ label: item.label, url: item.url }));
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(custom));
  } catch {
    // Ignorar errores de cuota/privacidad
  }
}

export function saveCustomLlmEndpoint(
  rawUrl: string,
  customLabel?: string,
  ctx?: LlmServerHostContext
): LlmEndpointPreset[] {
  const normUrl = normalizeLlmEndpointUrl(rawUrl);
  const current = loadSavedLlmEndpoints(ctx);
  if (!normUrl) return current;
  if (current.some((item) => isSameLlmEndpoint(item.url, normUrl))) {
    return current;
  }
  const label = (customLabel || "").trim() || formatLlmEndpointBadge(normUrl, ctx);
  const updated = [...current, { label, url: normUrl, builtin: false }];
  persistCustomLlmEndpoints(updated);
  return updated;
}

export function removeCustomLlmEndpoint(
  rawUrl: string,
  ctx?: LlmServerHostContext
): LlmEndpointPreset[] {
  const current = loadSavedLlmEndpoints(ctx);
  const updated = current.filter(
    (item) => item.builtin || !isSameLlmEndpoint(item.url, rawUrl)
  );
  persistCustomLlmEndpoints(updated);
  return updated;
}
