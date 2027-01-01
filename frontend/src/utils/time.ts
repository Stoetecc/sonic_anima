/**
 * Formats a duration in seconds into compact hours/minutes/seconds (`h m s`).
 * Pads minutes and seconds with leading zeros when a larger unit is present
 * to avoid layout jitter during live progress updates.
 */
export function formatHms(seconds?: number | null): string {
  if (seconds == null || !Number.isFinite(seconds)) return "0s";
  const total = Math.max(0, Math.round(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n: number) => String(n).padStart(2, "0");

  if (h > 0) return `${h}h ${pad(m)}m ${pad(s)}s`;
  if (m > 0) return `${m}m ${pad(s)}s`;
  return `${s}s`;
}

export function formatTimeSec(seconds?: number | null): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "0:00";
  const totalSec = Math.floor(seconds);
  const mins = Math.floor(totalSec / 60);
  const secs = totalSec % 60;
  return `${mins}:${secs < 10 ? "0" : ""}${secs}`;
}
