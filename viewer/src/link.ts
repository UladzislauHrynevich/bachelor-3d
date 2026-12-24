/** SK: Parametre adresy stránky: ?a=1 a #a=1 sú rovnocenné, # má prednosť.
 *  EN: Parameters of the page address: ?a=1 and #a=1 are equivalent, # wins. */
export function linkParams(search: string, hash: string): URLSearchParams {
  const params = new URLSearchParams(search);
  for (const [k, v] of new URLSearchParams(hash.replace(/^#/, ""))) params.set(k, v);
  return params;
}
