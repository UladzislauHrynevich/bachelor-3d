// SK: Tvár účastníka spoločnej prehliadky. Smajlík je prvý znak mena, preto ho server ani protokol nemusia poznať.
// EN: Face of a participant of the shared viewing. The emoji is the first character of the name, so neither the server
// nor the protocol has to know about it.

// jednoduché smajlíky: server vyhodí z mena spojky ZWJ / single-code emojis: the server strips ZWJ joiners from the name
export const FACES = ["😀", "😎", "🤖", "👻", "🐱", "🦊", "🐸", "🚀"];

const EMOJI = /^\p{Extended_Pictographic}\uFE0F?/u;

/** SK: Čo nakresliť do krúžku: smajlík zo začiatku mena, inak prvé písmeno.
 *  EN: What to draw in the circle: the emoji at the start of the name, otherwise the first letter. */
export function faceOf(name: string): string {
  return EMOJI.exec(name)?.[0] ?? ([...name][0] ?? "?").toUpperCase();
}

/** Meno bez smajlíka na začiatku. / The name without the emoji at its start. */
export const plainName = (name: string) => name.replace(EMOJI, "").trim();

/** SK: Vymení smajlík na začiatku mena; ten istý druhýkrát ho odstráni.
 *  EN: Replaces the emoji at the start of the name; the same one again removes it. */
export function withFace(name: string, face: string): string {
  return faceOf(name) === face ? plainName(name) : `${face} ${plainName(name)}`.trim();
}
