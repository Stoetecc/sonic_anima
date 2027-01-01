import React, { useEffect, useMemo, useState } from "react";
import { CopyCheck, FlaskConical, GitCommitHorizontal, Sliders } from "lucide-react";
import { AudioLabTab } from "../AudioLabTab/AudioLabTab";
import { AcousticDuplicatesModule } from "./modules/AcousticDuplicatesModule";
import { TrackTransitionModule } from "./modules/TrackTransitionModule";
import "./ExperimentsTab.css";

interface ExperimentsTabProps {
  onFocusTracksInVisualizer?: (trackIds: number[], primaryTrackId?: number) => void;
}

interface ExperimentModuleDef {
  id: string;
  title: string;
  subtitle: string;
  tag: string;
  icon: React.ReactNode;
  render: (props: ExperimentsTabProps) => React.ReactNode;
}

const STORAGE_KEY_ACTIVE_EXPERIMENT = "sonic_anima_active_experiment";

const EXPERIMENT_MODULES: ExperimentModuleDef[] = [
  {
    id: "track_transition",
    title: "Puente Sonoro (A → B)",
    subtitle:
      "Calcula una transición progresiva de X canciones entre dos pistas combinando MERT, CLAP, DSP, BPM, Camelot y letras.",
    tag: "Audio + Letras",
    icon: <GitCommitHorizontal size={15} />,
    render: () => <TrackTransitionModule />,
  },
  {
    id: "audio_lab",
    title: "Instrumentación & Mezcla",
    subtitle:
      "Auditoría pista a pista con Audio-LLM sobre un clip de audio: instrumentación detallada, roles en la mezcla y crítica de producción.",
    tag: "Audio-LLM",
    icon: <Sliders size={15} />,
    render: () => <AudioLabTab />,
  },
  {
    id: "acoustic_duplicates",
    title: "Auditor de Duplicados & Versiones",
    subtitle:
      "Detecta duplicados MP3 vs FLAC, tomas en vivo, remixes y gemelos sónicos por similitud coseno (CLAP/MERT).",
    tag: "Auditoría",
    icon: <CopyCheck size={15} />,
    render: (props) => (
      <AcousticDuplicatesModule
        onFocusTracksInVisualizer={props.onFocusTracksInVisualizer}
      />
    ),
  },
];

export const ExperimentsTab: React.FC<ExperimentsTabProps> = ({
  onFocusTracksInVisualizer,
}) => {
  const [activeId, setActiveId] = useState<string>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY_ACTIVE_EXPERIMENT);
      if (saved && EXPERIMENT_MODULES.some((m) => m.id === saved)) {
        return saved;
      }
    } catch {
      // ignore
    }
    return EXPERIMENT_MODULES[0].id;
  });

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY_ACTIVE_EXPERIMENT, activeId);
    } catch {
      // ignore
    }
  }, [activeId]);

  const activeModule = useMemo(
    () => EXPERIMENT_MODULES.find((m) => m.id === activeId) || EXPERIMENT_MODULES[0],
    [activeId]
  );

  return (
    <div className="experiments-tab-root">
      <div className="experiments-header-bar">
        <div className="experiments-title-block">
          <div className="experiments-icon-badge">
            <FlaskConical size={20} />
          </div>
          <div>
            <h2>Experimentos &amp; Utilidades</h2>
            <p>{activeModule.subtitle}</p>
          </div>
        </div>

        <div className="experiments-module-pills" role="tablist" aria-label="Módulos experimentales">
          {EXPERIMENT_MODULES.map((mod) => (
            <button
              key={mod.id}
              type="button"
              role="tab"
              aria-selected={mod.id === activeModule.id}
              className={`experiments-module-pill ${mod.id === activeModule.id ? "active" : ""}`}
              onClick={() => setActiveId(mod.id)}
            >
              {mod.icon}
              <span>{mod.title}</span>
              <span className="experiments-module-tag">{mod.tag}</span>
            </button>
          ))}
        </div>
      </div>

      {activeModule.render({ onFocusTracksInVisualizer })}
    </div>
  );
};
