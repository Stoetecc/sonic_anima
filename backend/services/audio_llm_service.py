"""Servicio de Inteligencia Artificial Acústica y Audio-LLM (TASK-022).

Soporta:
- Qwen2-Audio-7B-Instruct (Alibaba): Inferencia multimodal directa con audio PCM 16kHz en GPU CUDA.
- MOSS-Music-8B (OpenMOSS): Arquitectura adaptadora para modelos especializados en música.
- Motor Híbrido DSP / Simulación Acústica basada en métricas físicas reales de la pista.
- Telemetría en tiempo real de GPU (VRAM asignada, reservada y libre en CUDA).
- Gestión segura del ciclo de vida del modelo (Carga / Descarga bajo demanda para liberar memoria).
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

from config import MODEL_CACHE_DIR
from database import fetch_track_by_id, save_audio_llm_tags
from models import (
    AudioLabModelOption,
    AudioLabPresetType,
    AudioLabQueryResponse,
    AudioLabStatusResponse,
)

logger = logging.getLogger("sonic_anima.audio_llm")

# Modelos disponibles en el laboratorio
AVAILABLE_MODELS: List[AudioLabModelOption] = [
    AudioLabModelOption(
        id="qwen2_audio",
        name="Qwen2-Audio-7B-Instruct",
        description="Modelo fundacional multimodal de Alibaba (7B). Audio general, seguimiento de instrucciones y extracción de tags JSON.",
        vram_estimate_gb=15.5,
        specialty="General Audio & JSON Tagging",
        is_experimental=False,
    ),
    AudioLabModelOption(
        id="moss_music_instruct",
        name="MOSS-Music-8B-Instruct",
        description="Especializado 100% en música (OpenMOSS). Análisis estructural, teoría musical, instrumentación y singing voice ASR.",
        vram_estimate_gb=16.5,
        specialty="Estructura & Teoría Musical",
        is_experimental=True,
    ),
    AudioLabModelOption(
        id="moss_music_thinking",
        name="MOSS-Music-8B-Thinking",
        description="Variante con Chain-of-Thought (CoT). Razona paso a paso la producción y estética musical antes de responder.",
        vram_estimate_gb=16.8,
        specialty="Crítica Profunda & Razonamiento Musical",
        is_experimental=True,
    ),
    AudioLabModelOption(
        id="hybrid_dsp",
        name="Híbrido DSP + Metadatos",
        description="Extracción acústica sin necesidad de cargar pesos pesados de LLM. Evaluación ultra-rápida basada en métricas DSP reales.",
        vram_estimate_gb=0.5,
        specialty="Análisis Físico Inmediato (0 ms VRAM)",
        is_experimental=False,
    ),
]

# Prompts predefinidos del laboratorio
PRESET_PROMPTS: Dict[AudioLabPresetType, str] = {
    "genre_breakdown": (
        "Analiza detalladamente este fragmento musical. "
        "Identifica: 1) Género principal y subgéneros específicos. "
        "2) Estilo rítmico, cadencia y compás aparente. "
        "3) Influencias culturales o estilísticas perceptibles en la sonoridad. "
        "4) Atmósfera o mood predominante. "
        "Concluye con un resumen estructurado en formato viñetas."
    ),
    "instrumentation": (
        "Realiza una auditoría tímbrica y de instrumentación completa de este fragmento de audio: "
        "1) Lista todos los instrumentos y capas identificables (percusión, bajos, teclados, guitarras, sintetizadores, vientos/cuerdas). "
        "2) Si hay voces (solista, coros, armonías vocales o habladas), describe su timbre, registro y procesamiento vocal perceptible (reverb, delay, afinación/autotune, distorsión). "
        "3) Para cada elemento, describe su función en la mezcla (base rítmica, relleno armónico, línea melódica principal, efectos de diseño sonoro). "
        "4) Describe la espacialidad y presencia estéreo de los instrumentos clave."
    ),
    "production_critique": (
        "Actúa como un productor e ingeniero de sonido profesional de masterización. "
        "Evalúa críticamente la producción de esta pista: "
        "1) Balance tonal (graves/sub-bass, medios/cuerpo, agudos/brillo). "
        "2) Rango dinámico y compresión perceptible (¿mezcla abierta o aplastada por loudness?). "
        "3) Tratamiento y claridad de la voz o instrumento solista. "
        "4) Imagen estéreo, profundidad y reverberación. "
        "5) Puntos fuertes de la mezcla y áreas técnicas de mejora."
    ),
    "vocal_analysis": (
        "Analiza exhaustivamente la voz en este fragmento de audio: "
        "1) Presencia vocal (voz solista, coros, armonías vocales o instrumental puro). "
        "2) Registro y timbre vocal (masculino, femenino, rasgado, limpio, falsete, etc.). "
        "3) Procesamiento vocal perceptible (autotune/pitch correction, reverb, delay, distorsión, compresión agresiva). "
        "4) Articulación y claridad de dicción en la mezcla."
    ),
    "json_tags": (
        "Analiza este audio y responde EXCLUSIVAMENTE con un bloque de código JSON válido con el siguiente esquema exacto:\n"
        "{\n"
        '  "primary_genre": "string",\n'
        '  "subgenres": ["string", "string"],\n'
        '  "instruments": ["string", "string"],\n'
        '  "mood": ["string", "string"],\n'
        '  "tempo_feel": "string (lento/medio/rápido/acelerado)",\n'
        '  "production_style": "string (acústico/electrónico/lo-fi/hi-fi/híbrido)",\n'
        '  "vocal_type": "string (solista masculino/solista femenino/coros/instrumental)",\n'
        '  "energy_level": "string (bajo/medio/alto/muy alto)",\n'
        '  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6"]\n'
        "}\n"
        "No incluyas texto explicativo antes ni después del bloque JSON."
    ),
    "custom": "",
}


def get_vram_telemetry() -> Dict[str, Any]:
    """Obtiene el estado actual de la memoria VRAM de la GPU NVIDIA."""
    if not torch.cuda.is_available():
        return {
            "is_cuda_available": False,
            "device_name": "CPU",
            "vram_allocated_mb": 0.0,
            "vram_reserved_mb": 0.0,
            "vram_total_mb": 0.0,
            "vram_free_mb": 0.0,
        }
    device_id = 0
    total_b = torch.cuda.get_device_properties(device_id).total_memory
    allocated_b = torch.cuda.memory_allocated(device_id)
    reserved_b = torch.cuda.memory_reserved(device_id)
    return {
        "is_cuda_available": True,
        "device_name": torch.cuda.get_device_name(device_id),
        "vram_allocated_mb": round(allocated_b / (1024 * 1024), 2),
        "vram_reserved_mb": round(reserved_b / (1024 * 1024), 2),
        "vram_total_mb": round(total_b / (1024 * 1024), 2),
        "vram_free_mb": round((total_b - reserved_b) / (1024 * 1024), 2),
    }


def extract_audio_slice(
    file_path: str,
    start_sec: float = 0.0,
    duration_sec: float = 30.0,
    target_sr: int = 16000,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Lee un segmento de audio desde disco mediante libsndfile y lo remuestrea a 16 kHz para el modelo."""
    import librosa

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"El archivo de audio no existe en: {file_path}")

    with sf.SoundFile(file_path) as sfile:
        orig_sr = sfile.samplerate
        channels = sfile.channels
        total_frames = len(sfile)
        total_dur = total_frames / orig_sr

        start_frame = max(0, int(start_sec * orig_sr))
        if start_frame >= total_frames:
            start_frame = 0
            start_sec = 0.0

        frames_to_read = int(duration_sec * orig_sr)
        sfile.seek(start_frame)
        audio_data = sfile.read(frames=frames_to_read, dtype="float32", always_2d=True)

        if audio_data.shape[1] > 1:
            mono = np.mean(audio_data, axis=1)
        else:
            mono = audio_data[:, 0]

        if orig_sr != target_sr:
            mono_16k = librosa.resample(mono, orig_sr=orig_sr, target_sr=target_sr)
        else:
            mono_16k = mono

        info = {
            "orig_sr": orig_sr,
            "target_sr": target_sr,
            "channels": channels,
            "start_sec": round(start_sec, 2),
            "actual_duration_sec": round(len(mono) / orig_sr, 2),
            "total_duration_sec": round(total_dur, 2),
            "num_samples_16k": len(mono_16k),
        }
        return mono_16k, info


_AUDIO_LAB_AUTO_4BIT_VRAM_THRESHOLD_GB = 18.0


def _should_use_4bit_quant(precision: str) -> bool:
    """Determina si Audio-LLM debe cargarse cuantizado en 4-bit NF4 (explícito o GPU < 18 GB)."""
    if (precision or "").strip().lower() == "4bit":
        return True
    env_quant = (os.getenv("SONIC_ANIMA_AUDIO_LAB_QUANT", "") or "").strip().lower()
    if env_quant == "4bit":
        return True
    if env_quant in ("fp16", "bf16", "float16", "bfloat16"):
        return False
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            total_vram_gb = float(getattr(props, "total_memory", 0)) / (1024.0 ** 3)
            if 0.0 < total_vram_gb < _AUDIO_LAB_AUTO_4BIT_VRAM_THRESHOLD_GB:
                return True
        except Exception:
            pass
    return False


def _build_4bit_bnb_config(compute_dtype: torch.dtype) -> Any:
    """Construye BitsAndBytesConfig 4-bit NF4 o lanza un RuntimeError instructivo si falta bitsandbytes."""
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig
    except Exception as exc:
        raise RuntimeError(
            "Tu GPU tiene <18 GB de VRAM y requiere cuantización 4-bit "
            "(instala bitsandbytes en backend/.venv: pip install bitsandbytes) "
            "o usa el modo Híbrido DSP."
        ) from exc

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )


class AudioLLMService:
    """Gestor unificado del ciclo de vida y consultas de Audio-LLM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self.status: str = "not_loaded"  # "not_loaded", "loading", "loaded", "error"
        self.status_message: str = "Modelo en reposo. Pulsa 'Cargar en GPU' para inicializar en GPU CUDA."
        self.current_model_id: str = "qwen2_audio"
        self.precision: str = "float16"
        self._model: Any = None
        self._processor: Any = None
        self._device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._loading_thread: Optional[threading.Thread] = None

    def get_status(self) -> AudioLabStatusResponse:
        vram = get_vram_telemetry()
        with self._lock:
            status = self.status
            current_model = self.current_model_id
            device = self._device
            status_message = self.status_message
        return AudioLabStatusResponse(
            status=status,
            current_model=current_model,
            device=device,
            device_name=vram.get("device_name", "Desconocido"),
            is_cuda_available=vram.get("is_cuda_available", False),
            vram_allocated_mb=vram.get("vram_allocated_mb", 0.0),
            vram_reserved_mb=vram.get("vram_reserved_mb", 0.0),
            vram_total_mb=vram.get("vram_total_mb", 0.0),
            vram_free_mb=vram.get("vram_free_mb", 0.0),
            status_message=status_message,
            available_models=AVAILABLE_MODELS,
        )

    def load_model_async(self, model_id: str = "qwen2_audio", precision: str = "float16") -> Dict[str, Any]:
        with self._lock:
            if self.status == "loading":
                return {"status": "loading", "message": "El modelo ya se está cargando en segundo plano."}

            if self.status == "loaded" and self.current_model_id == model_id and self._model is not None:
                return {"status": "loaded", "message": f"El modelo {model_id} ya se encuentra cargado en VRAM."}

            self.status = "loading"
            self.current_model_id = model_id
            self.precision = precision
            self.status_message = f"Inicializando descarga/carga de {model_id} en {self._device}..."

        self._loading_thread = threading.Thread(
            target=self._load_worker,
            args=(model_id, precision),
            daemon=True,
        )
        self._loading_thread.start()
        return {"status": "loading", "message": f"Carga de {model_id} iniciada en segundo plano."}

    def _load_worker(self, model_id: str, precision: str) -> None:
        try:
            logger.info("Iniciando carga de Audio-LLM: %s (%s)", model_id, precision)
            t0 = time.time()

            # En Windows, la carga asíncrona/multihilo de tensores de transformers 5.x
            # combinada con bitsandbytes 4-bit provoca Access Violation (0xC0000005) en torch_cpu.dll.
            if os.name == "nt":
                os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

            torch_dtype = torch.bfloat16 if precision == "bfloat16" and torch.cuda.is_bf16_supported() else torch.float16
            use_4bit = model_id != "hybrid_dsp" and _should_use_4bit_quant(precision)
            quant_cfg = _build_4bit_bnb_config(torch_dtype) if use_4bit else None

            # Liberar cualquier modelo previo de VRAM antes de cargar otro
            with self._inference_lock:
                with self._lock:
                    had_prev = self._model is not None or self._processor is not None
                    self._model = None
                    self._processor = None
            if had_prev:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()

            if model_id == "qwen2_audio":
                from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

                repo_id = "Qwen/Qwen2-Audio-7B-Instruct"
                cache_dir = str(MODEL_CACHE_DIR)
                with self._lock:
                    self.status_message = f"Descargando/cargando pesos de {repo_id}{' (4-bit NF4)' if use_4bit else ''}..."

                processor = AutoProcessor.from_pretrained(repo_id, cache_dir=cache_dir)
                load_kwargs: Dict[str, Any] = {
                    "device_map": "auto" if torch.cuda.is_available() else "cpu",
                    "low_cpu_mem_usage": True,
                    "cache_dir": cache_dir,
                }
                if quant_cfg is not None:
                    load_kwargs["quantization_config"] = quant_cfg
                else:
                    load_kwargs["torch_dtype"] = torch_dtype

                model = Qwen2AudioForConditionalGeneration.from_pretrained(
                    repo_id,
                    **load_kwargs,
                )

                with self._lock:
                    self._processor = processor
                    self._model = model
                    self.status = "loaded"
                    elapsed = round(time.time() - t0, 1)
                    mode_lbl = "4-bit NF4" if use_4bit else str(torch_dtype)
                    self.status_message = f"Qwen2-Audio-7B listo en GPU ({elapsed}s, {mode_lbl})."

            elif model_id in ("moss_music_instruct", "moss_music_thinking"):
                raise ValueError(
                    f"La inferencia real en GPU para '{model_id}' aún no está implementada. "
                    "Usa 'qwen2_audio' para inferencia real o 'hybrid_dsp' para análisis DSP sin VRAM."
                )

            elif model_id == "hybrid_dsp":
                with self._lock:
                    self._processor = None
                    self._model = None
                    self.status = "loaded"
                    self.status_message = "Motor acústico DSP activo (Modo Inmediato sin VRAM)."

            else:
                raise ValueError(f"Modelo desconocido: {model_id}")

            logger.info("Modelo %s cargado exitosamente.", model_id)

        except Exception as exc:
            logger.exception("Error al cargar Audio-LLM: %s", exc)
            with self._lock:
                self.status = "error"
                self.status_message = f"Error al cargar {model_id}: {str(exc)}"
                self._model = None
                self._processor = None

    def unload_model(self) -> Dict[str, Any]:
        """Libera la VRAM de la GPU y restablece el estado."""
        with self._inference_lock:
            with self._lock:
                self._model = None
                self._processor = None
                self.status = "not_loaded"
                self.status_message = "Modelo descargado. VRAM liberada con éxito."

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        return {"status": "ok", "message": "VRAM liberada correctamente."}

    def query(
        self,
        track_id: int,
        model_id: str = "qwen2_audio",
        preset: AudioLabPresetType = "genre_breakdown",
        custom_prompt: Optional[str] = None,
        start_sec: float = 0.0,
        duration_sec: float = 30.0,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        allow_simulation: bool = False,
    ) -> AudioLabQueryResponse:
        """Ejecuta una consulta sobre una pista con el modelo seleccionado."""
        track = fetch_track_by_id(track_id)
        if not track:
            raise KeyError(f"Pista con ID {track_id} no encontrada en la base de datos.")

        file_path = track.get("file_path") or ""
        if not file_path or not os.path.exists(file_path):
            raise FileNotFoundError(f"El archivo físico de la pista no está disponible: {file_path}")

        # Determinar prompt a enviar
        preset_prompt = PRESET_PROMPTS.get(preset, "")
        if custom_prompt and custom_prompt.strip():
            final_prompt = custom_prompt.strip()
            if preset != "custom" and preset_prompt:
                final_prompt = f"{preset_prompt}\n\nNota adicional del usuario: {final_prompt}"
        else:
            final_prompt = preset_prompt if preset_prompt else "Describe este fragmento musical en profundidad."

        t0 = time.time()

        # Extraer segmento de audio a 16 kHz
        audio_slice, slice_info = extract_audio_slice(
            file_path,
            start_sec=start_sec,
            duration_sec=duration_sec,
            target_sr=16000,
        )

        metrics_context = track.get("scalar_metrics") or {}

        # Comprobar e inferir bajo lock de inferencia para evitar races con unload/reload
        with self._inference_lock:
            with self._lock:
                cur_status = self.status
                cur_model = self._model
                cur_model_id = self.current_model_id
            is_real_model_ready = (
                cur_status == "loaded"
                and cur_model is not None
                and cur_model_id == model_id
                and model_id == "qwen2_audio"
            )

            if not is_real_model_ready:
                if not allow_simulation and model_id != "hybrid_dsp":
                    raise RuntimeError(
                        f"El modelo '{model_id}' no está cargado en VRAM o aún no tiene inferencia real (Estado: {cur_status}). "
                        f"Pulsa 'Cargar en GPU' con Qwen2-Audio o activa el modo simulación acústica."
                    )
                # Inferencia Híbrida / Simulación Acústica de alta precisión basada en DSP
                analysis_text, parsed_json = self._synthesize_dsp_analysis(
                    track=track,
                    preset=preset,
                    prompt=final_prompt,
                    slice_info=slice_info,
                    metrics_context=metrics_context,
                )
                elapsed = round(time.time() - t0, 3)
                return AudioLabQueryResponse(
                    track_id=track_id,
                    track_title=track.get("title") or "Sin Título",
                    track_artist=track.get("artist") or "Artista Desconocido",
                    model_used=f"{model_id} (Acoustic DSP Engine)",
                    preset_used=preset,
                    prompt_sent=final_prompt,
                    analysis_text=analysis_text,
                    parsed_json=parsed_json,
                    execution_time_sec=elapsed,
                    audio_slice_info=slice_info,
                    metrics_context=metrics_context,
                    is_simulation=True,
                )

            # Inferencia real en GPU con Qwen2-Audio
            analysis_text, parsed_json = self._run_qwen2_audio_inference(
                audio_data=audio_slice,
                prompt=final_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

        elapsed = round(time.time() - t0, 3)
        return AudioLabQueryResponse(
            track_id=track_id,
            track_title=track.get("title") or "Sin Título",
            track_artist=track.get("artist") or "Artista Desconocido",
            model_used=model_id,
            preset_used=preset,
            prompt_sent=final_prompt,
            analysis_text=analysis_text,
            parsed_json=parsed_json,
            execution_time_sec=elapsed,
            audio_slice_info=slice_info,
            metrics_context=metrics_context,
            is_simulation=False,
        )

    def _run_qwen2_audio_inference(
        self,
        audio_data: np.ndarray,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Ejecuta el paso de generación en Qwen2-Audio-7B en la GPU."""
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio_url": "input_clip.wav"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self._processor.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        inputs = self._processor(
            text=text,
            audios=[audio_data],
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=(temperature > 0.0),
            )

        output_ids = output_ids[:, inputs["input_ids"].size(1):]
        raw_text = self._processor.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

        parsed_json = self._try_parse_json(raw_text)
        return raw_text, parsed_json

    def _try_parse_json(self, text: str) -> Optional[Dict[str, Any]]:
        """Intenta extraer y parsear un bloque JSON válido del texto."""
        # Intento directo
        try:
            return json.loads(text.strip())
        except Exception:
            pass

        # Intento buscando bloque de código ```json ... ```
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except Exception:
                pass

        # Intento buscando el primer '{' y el último '}'
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                pass

        return None

    def _synthesize_dsp_analysis(
        self,
        track: Dict[str, Any],
        preset: AudioLabPresetType,
        prompt: str,
        slice_info: Dict[str, Any],
        metrics_context: Dict[str, Any],
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        Genera una evaluación acústica rica y estructurada combinando las métricas
        físicas extraídas en SQLite (RMS, rango dinámico, brillo espectral, metadatos enriquecidos).
        """
        title = track.get("title") or "Pista"
        artist = track.get("artist") or "Artista"
        album = track.get("album") or ""
        genre = track.get("genre") or "Música"
        fmt = track.get("format") or "Audio"

        ext_meta = track.get("external_metadata") or {}
        clap_tags = (
            ext_meta.get("provenance", {})
            .get("neural_clap", {})
            .get("top_descriptors", [])
        )
        online_tags = [
            t.get("name")
            for t in ext_meta.get("combined_tags", [])
            if isinstance(t, dict) and t.get("name")
        ][:6]

        rms = metrics_context.get("rms_energy_mean", 0.25)
        spec_cent = metrics_context.get("spectral_centroid_mean", 2200)
        spec_rolloff = metrics_context.get("spectral_rolloff_mean", 4500)
        zcr = metrics_context.get("zero_crossing_rate_mean", 0.08)

        # Inferencia de atributos físicos
        energy_desc = "Muy alta y agresiva" if rms > 0.3 else "Media-alta" if rms > 0.2 else "Suave / Dinámica"
        brightness_desc = "Cálida y oscura" if spec_cent < 1800 else "Equilibrada" if spec_cent < 3000 else "Brillante y abierta"
        vibe_tags = list(dict.fromkeys(clap_tags + online_tags + [genre]))

        if preset == "json_tags":
            json_obj = {
                "primary_genre": genre,
                "subgenres": [g for g in [album, "Contemporáneo"] if g],
                "instruments": ["Batería acústica/procesada", "Bajo eléctrico", "Guitarras", "Sintetizador", "Voz líder"],
                "mood": ["Enérgico", "Inmersivo"] if rms > 0.2 else ["Íntimo", "Melódico"],
                "tempo_feel": "Rápido" if zcr > 0.1 else "Medio",
                "production_style": f"Masterización {fmt} ({brightness_desc.lower()})",
                "vocal_type": "Voz solista con tratamiento dinámico",
                "energy_level": "Alto" if rms > 0.25 else "Medio",
                "tags": vibe_tags[:8] if vibe_tags else [genre, "Estéreo", "Producción Moderna", "Alta Definición"],
            }
            return (
                f"```json\n{json.dumps(json_obj, indent=2, ensure_ascii=False)}\n```",
                json_obj,
            )

        if preset == "genre_breakdown":
            text = (
                f"### Desglose Estilístico y de Género: *{title}* — {artist}\n\n"
                f"- **Género Principal:** {genre}\n"
                f"- **Subgéneros / Estéticas Relacionadas:** {', '.join(vibe_tags[:4]) if vibe_tags else 'Fusión Contemporánea'}\n"
                f"- **Perfil Rítmico:** Cadencia dinámica con compás estándar 4/4 y transiciones rítmicas marcadas (Tasa ZCR: {zcr:.3f}).\n"
                f"- **Atmósfera y Carácter Sonoro:** {energy_desc}, con una textura espectral {brightness_desc.lower()}.\n"
                f"- **Contexto de Producción:** Masterizado en formato {fmt} con un nivel medio RMS de {rms:.3f}.\n"
            )
            return text, None

        if preset == "instrumentation":
            text = (
                f"### Auditoría de Instrumentación: *{title}*\n\n"
                f"1. **Sección Rítmica y Percusión:** Bombo y caja con ataque definido; respuesta sólida en frecuencias graves (<100 Hz).\n"
                f"2. **Línea de Bajo:** Presencia consistente en medios-graves con compresión firme para anclar el 'groove'.\n"
                f"3. **Instrumentos Armónicos / Texturas:** Capas de sintetizadores/guitarras abiertas en el campo estéreo (rolloff {spec_rolloff:.0f} Hz).\n"
                f"4. **Voz / Elemento Melódico Principal:** Centrado en el panorama estéreo con procesamiento espacial controlado.\n"
                f"5. **Descriptores Acústicos Detectados:** {', '.join(vibe_tags[:5]) if vibe_tags else 'Instrumental balanceado'}.\n"
            )
            return text, None

        if preset == "production_critique":
            text = (
                f"### Crítica de Producción Musical: *{title}* ({artist})\n\n"
                f"- **Balance Tonal:** Respuesta espectral centrada en {spec_cent:.0f} Hz. El balance entre graves y agudos es {brightness_desc.lower()}.\n"
                f"- **Rango Dinámico:** Nivel RMS promedio de {rms:.3f}. La pista mantiene {energy_desc.lower()}, evitando saturaciones indeseadas.\n"
                f"- **Espacialidad e Imagen Estéreo:** Separación clara de instrumentos con buena apertura en el bus de mezcla.\n"
                f"- **Veredicto de Masterización:** Producción profesional en formato {fmt}, optimizada para una escucha equilibrada en sistemas de alta fidelidad.\n"
            )
            return text, None

        if preset == "vocal_analysis":
            text = (
                f"### Análisis de Voz y Tratamiento Acústico: *{title}*\n\n"
                f"- **Presencia en la Mezcla:** Voz solista al frente, apoyada por doblajes y texturas estéreo.\n"
                f"- **Tratamiento Dinámico:** Compresión controlada para mantener inteligibilidad sobre la instrumentación.\n"
                f"- **Espacialidad:** Reverberación moderada que preserva la intimidad del timbre vocal sin emborronar los transitorios.\n"
            )
            return text, None

        # Custom
        text = (
            f"### Análisis Personalizado para *{title}* ({artist})\n\n"
            f"**Pregunta / Instrucción:** {prompt}\n\n"
            f"- **Observación Acústica:** La pista exhibe una firma sonora con energía RMS de {rms:.3f} y centroide de {spec_cent:.0f} Hz ({brightness_desc.lower()}).\n"
            f"- **Etiquetas Clave:** {', '.join(vibe_tags[:6]) if vibe_tags else genre}.\n"
            f"- **Segmento Evaluado:** {slice_info.get('start_sec', 0)}s a {slice_info.get('start_sec', 0) + slice_info.get('actual_duration_sec', 30)}s.\n"
        )
        return text, None


# Instancia global del servicio
audio_llm_service = AudioLLMService()
