"""Modelos Pydantic v2 versionados y estables para la API de exportación RO (/api/export/v1/*).

Estos DTOs son intencionalmente independientes de `backend/models.py` para ofrecer
un contrato estable a consumidores externos de solo lectura.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ExportV1LibraryCounts(BaseModel):
    """Conteos rápidos de disponibilidad para exportación en la biblioteca."""

    completed_tracks: int = 0
    tracks_with_lyrics: int = 0
    tracks_llm_analyzed: int = 0
    albums_llm_analyzed: int = 0


class ExportV1StatusResponse(BaseModel):
    """Estado de la API de exportación RO v1."""

    status: Literal["ok"] = "ok"
    service: str = "sonic-anima"
    api_version: str = "v1"
    export_enabled: bool = True
    read_only: bool = True
    fts5_available: bool = True
    counts: ExportV1LibraryCounts


class ExportV1StoryActItem(BaseModel):
    """Acto narrativo dentro de la historia de un álbum conceptual."""

    act_title: str = ""
    track_range: str = ""
    summary: str = ""


class ExportV1ClusteredTopicItem(BaseModel):
    """Sub-tema clusterizado asignado a una pista."""

    id: int
    name: str
    macro_theme_id: Optional[int] = None
    confidence: float = 1.0


class ExportV1TrackSearchItem(BaseModel):
    """Elemento resumido devuelto por GET /api/export/v1/tracks/search."""

    id: int
    partial_hash: str = ""
    title: str = ""
    artist: str = ""
    album: str = ""
    year: Optional[int] = None
    language: str = ""
    lyrics_status: str = "pending"
    llm_status: str = "pending"
    macro_theme: Optional[str] = None
    macro_theme_id: Optional[int] = None
    macro_theme_slug: Optional[str] = None
    macro_theme_color: Optional[str] = None
    sub_topics: List[str] = Field(default_factory=list)
    summary: str = ""
    key_quote: str = ""
    lyrics_excerpt: str = ""
    llm_analyzed_at: Optional[str] = None


class ExportV1TrackSearchResponse(BaseModel):
    """Respuesta paginada de GET /api/export/v1/tracks/search."""

    total: int
    limit: int
    offset: int
    items: List[ExportV1TrackSearchItem] = Field(default_factory=list)


class ExportV1TrackAlbumProfile(BaseModel):
    """Perfil conceptual/narrativo del álbum asociado a una pista.

    `full_story` y `story_acts` solo se incluyen cuando se pide `include_album_story=true`.
    """

    album_id: int
    album_name: str = ""
    artist_name: str = ""
    year: Optional[int] = None
    macro_theme: Optional[str] = None
    macro_theme_id: Optional[int] = None
    macro_theme_slug: Optional[str] = None
    macro_theme_color: Optional[str] = None
    secondary_macro_theme: Optional[str] = None
    secondary_macro_theme_id: Optional[int] = None
    sub_topics: List[str] = Field(default_factory=list)
    narrative_type: str = "thematic_cycle"
    concept_summary: str = ""
    narrative_arc: str = ""
    emotional_progression: str = ""
    recurring_motifs: List[str] = Field(default_factory=list)
    dominant_tone: str = ""
    album_valence: Optional[float] = None
    cohesion_score: Optional[float] = None
    track_count: int = 0
    track_order: int = 0
    role_in_album: str = ""
    tracks_signature: str = ""
    llm_analyzed_at: Optional[str] = None
    full_story: Optional[str] = None
    story_acts: Optional[List[ExportV1StoryActItem]] = None


class ExportV1TrackDetailResponse(BaseModel):
    """Detalle completo de letra, análisis LLM y álbum opcional de una pista."""

    id: int
    track_id: int
    partial_hash: str = ""
    title: str = ""
    artist: str = ""
    album: str = ""
    year: Optional[int] = None
    genre: str = ""
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    duration_sec: float = 0.0
    is_instrumental: bool = False
    lyrics_status: str = "pending"
    language: str = ""
    plain_lyrics: str = ""
    synced_lrc: str = ""
    is_synced: bool = False
    lyric_line_count: int = 0
    source: str = ""
    fetched_at: Optional[str] = None
    llm_status: str = "pending"
    macro_theme: Optional[str] = None
    macro_theme_id: Optional[int] = None
    macro_theme_slug: Optional[str] = None
    macro_theme_color: Optional[str] = None
    sub_topics: List[str] = Field(default_factory=list)
    clustered_topics: List[ExportV1ClusteredTopicItem] = Field(default_factory=list)
    summary: str = ""
    emotional_tone: str = ""
    lyric_valence: Optional[float] = None
    poetic_density: Optional[float] = None
    key_quote: str = ""
    llm_model: str = ""
    llm_analyzed_at: Optional[str] = None
    album_profile: Optional[ExportV1TrackAlbumProfile] = None


class ExportV1AlbumSearchItem(BaseModel):
    """Elemento resumido devuelto por GET /api/export/v1/albums/search."""

    id: int
    artist_name: str = ""
    album_name: str = ""
    year: Optional[int] = None
    macro_theme: Optional[str] = None
    macro_theme_id: Optional[int] = None
    macro_theme_slug: Optional[str] = None
    macro_theme_color: Optional[str] = None
    secondary_macro_theme: Optional[str] = None
    secondary_macro_theme_id: Optional[int] = None
    sub_topics: List[str] = Field(default_factory=list)
    narrative_type: str = "thematic_cycle"
    concept_summary: str = ""
    dominant_tone: str = ""
    album_valence: Optional[float] = None
    cohesion_score: Optional[float] = None
    track_count: int = 0
    tracks_signature: str = ""
    llm_analyzed_at: Optional[str] = None


class ExportV1AlbumSearchResponse(BaseModel):
    """Respuesta paginada de GET /api/export/v1/albums/search."""

    total: int
    limit: int
    offset: int
    items: List[ExportV1AlbumSearchItem] = Field(default_factory=list)


class ExportV1AlbumTrackItem(BaseModel):
    """Pista enlazada dentro del perfil narrativo de un álbum."""

    track_id: int
    partial_hash: str = ""
    title: str = ""
    artist: str = ""
    track_order: int = 0
    role_in_album: str = ""
    macro_theme: Optional[str] = None
    macro_theme_id: Optional[int] = None
    track_summary: str = ""
    key_quote: str = ""
    emotional_tone: str = ""
    language: str = ""
    llm_analyzed_at: Optional[str] = None


class ExportV1AlbumDetailResponse(BaseModel):
    """Perfil narrativo completo de un álbum analizado."""

    id: int
    artist_name: str = ""
    album_name: str = ""
    year: Optional[int] = None
    genre: str = ""
    macro_genre: str = ""
    clean_subgenres: List[str] = Field(default_factory=list)
    macro_theme: Optional[str] = None
    macro_theme_id: Optional[int] = None
    macro_theme_slug: Optional[str] = None
    macro_theme_color: Optional[str] = None
    secondary_macro_theme: Optional[str] = None
    secondary_macro_theme_id: Optional[int] = None
    sub_topics: List[str] = Field(default_factory=list)
    concept_summary: str = ""
    narrative_arc: str = ""
    narrative_type: str = "thematic_cycle"
    full_story: str = ""
    story_acts: List[ExportV1StoryActItem] = Field(default_factory=list)
    emotional_progression: str = ""
    recurring_motifs: List[str] = Field(default_factory=list)
    dominant_tone: str = ""
    album_valence: Optional[float] = None
    cohesion_score: Optional[float] = None
    track_count: int = 0
    tracks_signature: str = ""
    llm_model: str = ""
    llm_analyzed_at: Optional[str] = None
    tracks: List[ExportV1AlbumTrackItem] = Field(default_factory=list)
