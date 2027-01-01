/**
 * Migración única de claves heredadas en localStorage/sessionStorage
 * (music_galaxy_* y mgs_*) hacia sonic_anima_* para preservar preferencias del usuario.
 */
const LEGACY_PREFIXES = ["music_galaxy_", "mgs_"] as const;
const TARGET_PREFIX = "sonic_anima_";

function migrateStorageArea(storage: Storage): void {
  try {
    const keysToMigrate: string[] = [];
    for (let i = 0; i < storage.length; i += 1) {
      const key = storage.key(i);
      if (!key) continue;
      if (LEGACY_PREFIXES.some((prefix) => key.startsWith(prefix))) {
        keysToMigrate.push(key);
      }
    }

    for (const oldKey of keysToMigrate) {
      const matchedPrefix = LEGACY_PREFIXES.find((prefix) => oldKey.startsWith(prefix));
      if (!matchedPrefix) continue;
      const newKey = `${TARGET_PREFIX}${oldKey.slice(matchedPrefix.length)}`;
      const oldValue = storage.getItem(oldKey);
      if (oldValue !== null && storage.getItem(newKey) === null) {
        storage.setItem(newKey, oldValue);
      }
      storage.removeItem(oldKey);
    }
  } catch {
    // Ignorar errores de almacenamiento (modo privado o cuota excedida)
  }
}

export function migrateLegacyStorageKeys(): void {
  if (typeof window === "undefined") return;
  migrateStorageArea(window.localStorage);
  migrateStorageArea(window.sessionStorage);
}
