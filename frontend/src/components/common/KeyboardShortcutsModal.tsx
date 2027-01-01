import React, { useEffect, useRef } from "react";
import { Keyboard, X } from "lucide-react";
import "./CommandPalette.css";

interface KeyboardShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

const SHORTCUTS = [
  { keys: "Ctrl + K / Cmd + K", desc: "Abrir paleta de comandos y búsqueda global" },
  { keys: "?", desc: "Mostrar u ocultar esta hoja de atajos" },
  { keys: "Espacio", desc: "Reproducir o pausar el reproductor global" },
  { keys: "Esc", desc: "Cerrar modales, paleta o cajones activos" },
  { keys: "1", desc: "Ir a Lírica, Temas & Chatbot IA" },
  { keys: "2", desc: "Ir a Descubrimiento & Last.fm" },
  { keys: "3", desc: "Ir a Constelaciones 3D" },
  { keys: "4", desc: "Ir a Experimentos" },
  { keys: "5", desc: "Ir a Procesamiento" },
  { keys: "6", desc: "Ir a Opciones" },
  { keys: "R", desc: "Resetear cámara y selección en Constelaciones 3D" },
];

export const KeyboardShortcutsModal: React.FC<KeyboardShortcutsModalProps> = ({
  open,
  onClose,
}) => {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    closeBtnRef.current?.focus();
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="cp-backdrop" onClick={onClose}>
      <div
        className="cp-shortcuts-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="Atajos de teclado"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="cp-shortcuts-head">
          <h3>
            <Keyboard size={16} />
            <span>Atajos de teclado</span>
          </h3>
          <button
            ref={closeBtnRef}
            type="button"
            className="gp-icon-btn"
            onClick={onClose}
            aria-label="Cerrar atajos de teclado"
          >
            <X size={16} />
          </button>
        </div>
        <div className="cp-shortcuts-list">
          {SHORTCUTS.map((s) => (
            <div key={s.keys} className="cp-shortcut-row">
              <span>{s.desc}</span>
              <span className="cp-kbd">{s.keys}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
