// SK: Otáčanie kamery myšou alebo prstom: citlivosť 1 je pôvodných 0,2° na pixel.
// EN: Turning the camera with the mouse or a finger: sensitivity 1 is the original 0.2° per pixel.

export const DEG_PER_PX = 0.2;
export const MIN_SENS = 0.1, MAX_SENS = 5;

/** SK: Citlivosť z panela alebo úložiska; prázdna alebo neplatná hodnota je 1, ostatné sa orežú na povolený rozsah.
 *  EN: Sensitivity from the panel or the storage; an empty or invalid value is 1, others are clamped to the allowed range. */
export function sensitivity(text: string | null): number {
  const v = Number(text);
  return text?.trim() && Number.isFinite(v) && v > 0 ? Math.min(MAX_SENS, Math.max(MIN_SENS, v)) : 1;
}
