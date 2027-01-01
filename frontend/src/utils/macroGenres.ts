export interface CanonicalMacroGenre {
  id: number;
  slug: string;
  name: string;
  color_hex: string;
  description: string;
}

export const CANONICAL_MACRO_GENRES: CanonicalMacroGenre[] = [
  { id: 1, slug: "metal", name: "Metal", color_hex: "#ef4444", description: "Heavy, thrash, death, black, doom, progressive metal y metalcore." },
  { id: 2, slug: "rock", name: "Rock", color_hex: "#f97316", description: "Classic rock, hard rock, rock progresivo, psicodélico y grunge." },
  { id: 3, slug: "pop", name: "Pop", color_hex: "#ec4899", description: "Pop, synth-pop, dream pop, electropop, art pop, K-Pop y J-Pop." },
  { id: 4, slug: "electronica", name: "Electrónica", color_hex: "#06b6d4", description: "Techno, house, drum & bass, trance, IDM, synthwave y electro." },
  { id: 5, slug: "hip_hop_rap", name: "Hip-Hop & Rap", color_hex: "#eab308", description: "Hip-hop, boom bap, trap, rap alternativo y grime." },
  { id: 6, slug: "rnb_soul", name: "R&B & Soul", color_hex: "#a855f7", description: "R&B contemporáneo, neo-soul, motown y soul clásico." },
  { id: 7, slug: "jazz", name: "Jazz", color_hex: "#3b82f6", description: "Bebop, modal jazz, jazz fusión, nu-jazz y jazz contemporáneo." },
  { id: 8, slug: "blues", name: "Blues", color_hex: "#6366f1", description: "Delta blues, Chicago blues, electric blues y R&B tradicional." },
  { id: 9, slug: "folk_acustico", name: "Folk & Acústico", color_hex: "#10b981", description: "Folk, indie folk, americana, country y cantautor acústico." },
  { id: 10, slug: "clasica_orquestal", name: "Clásica & Orquestal", color_hex: "#e2e8f0", description: "Música clásica, sinfónica, cámara, ópera y neoclásico." },
  { id: 11, slug: "bandas_sonoras_ost", name: "Bandas Sonoras & OST", color_hex: "#14b8a6", description: "Cine, videojuegos (VGM), anime OST y partituras cinematográficas." },
  { id: 12, slug: "ambient_experimental", name: "Ambient & Experimental", color_hex: "#64748b", description: "Ambient, dark ambient, drone, noise e industrial experimental." },
  { id: 13, slug: "punk_hardcore", name: "Punk & Hardcore", color_hex: "#f43f5e", description: "Punk rock, hardcore punk, post-hardcore, pop punk y emo." },
  { id: 14, slug: "indie_alternativo", name: "Indie & Alternativo", color_hex: "#84cc16", description: "Indie rock, alternativo, shoegaze, post-punk, post-rock y math rock." },
  { id: 15, slug: "latino_world", name: "Latino & World", color_hex: "#f59e0b", description: "Flamenco, salsa, bossa nova, tango, afrobeat y fusión global." },
  { id: 16, slug: "funk_disco_reggae", name: "Funk, Disco & Reggae", color_hex: "#22c55e", description: "Funk, disco, nu-disco, reggae, dub y ska." },
];

export const MACRO_GENRE_COLOR_BY_ID: Record<number, string> = Object.fromEntries(
  CANONICAL_MACRO_GENRES.map((g) => [g.id, g.color_hex])
);
