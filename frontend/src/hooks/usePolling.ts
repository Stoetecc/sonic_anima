import { useEffect, useRef } from "react";

interface UsePollingOptions {
  immediate?: boolean;
}

/**
 * Polling secuencial seguro:
 * - Nunca solapa peticiones en vuelo (usa setTimeout tras finalizar la iteración anterior).
 * - Se pausa automáticamente mientras la pestaña está oculta (`document.hidden`).
 * - Dispara al instante al volver a primer plano.
 * - Cancela limpiamente en unmount o cambio de parámetros.
 */
export function usePolling(
  callback: () => Promise<void> | void,
  intervalMs: number,
  enabled: boolean = true,
  options?: UsePollingOptions
): void {
  const cbRef = useRef(callback);
  cbRef.current = callback;

  const immediate = options?.immediate ?? false;

  useEffect(() => {
    if (!enabled || intervalMs <= 0) return;

    let cancelled = false;
    let inFlight = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const clearTimer = () => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
    };

    const scheduleNext = () => {
      if (cancelled || document.hidden) return;
      clearTimer();
      timer = setTimeout(() => {
        void tick();
      }, intervalMs);
    };

    const tick = async () => {
      if (cancelled || inFlight || document.hidden) return;
      inFlight = true;
      try {
        await cbRef.current();
      } catch {
        // Los errores se gestionan dentro de cada callback
      } finally {
        inFlight = false;
        scheduleNext();
      }
    };

    const handleVisibilityChange = () => {
      if (cancelled) return;
      if (document.hidden) {
        clearTimer();
      } else {
        clearTimer();
        void tick();
      }
    };

    document.addEventListener("visibilitychange", handleVisibilityChange);
    if (immediate) {
      void tick();
    } else {
      scheduleNext();
    }

    return () => {
      cancelled = true;
      clearTimer();
      document.removeEventListener("visibilitychange", handleVisibilityChange);
    };
  }, [intervalMs, enabled, immediate]);
}
