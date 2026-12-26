// A person's appearance: the very text the game keeps (PersonAppearance.to_text / from_text).
export const blank = () => ({
  id: 'person', seed: 1, body: 0, stature: 1, shape: { weight: 0, muscle: 0, age: 0, origin: { african: 0, asian: 0, caucasian: 0 } }, face: { base: 'face_00', traits: {} },
  skin: { melanin: .55, blood: .85, freckles: 0, age: .1, pores: .8, oil: .35 }, makeup: { lips: 0, lip_color: '#8a2f35', gloss: 0, blush: 0, eyes: 0, eye_color: '#4a332c', mascara: 0 },
  eyes: { dark: '#1c0e07', light: '#5a3a22', pupil: .36, veins: .5 }, brows: { density: .8 }, beard: { style: 'none', length: 1, shadow: 0 },
  hair: { style: 'none', color: '#1a110c', tip_color: '', grey: 0, length: 1, volume: 1, wave: 0, curl: 0, fringe: 0, part: '', shine: 1, streaks: 0, streak_color: '#a5763f' }, outfit: { top: null, bottom: null, full: null, shoes: null, accessory: null },
});
export function merged(a, b) { for (const k in b) if (b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a[k] && typeof a[k] === 'object') merged(a[k], b[k]); else a[k] = b[k]; return a; }
export const EYES = { brown: ['Castanho', '#1c0e07', '#5a3a22'], dark: ['Preto', '#0c0604', '#2c1a10'], hazel: ['Mel', '#241609', '#553c22'], green: ['Verde', '#1e2416', '#525a40'], blue: ['Azul', '#222f3a', '#6a7d88'], grey: ['Cinza', '#2b3237', '#8c989c'] };
