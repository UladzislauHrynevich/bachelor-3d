/** SK: Prečíta telo odpovede a hlási priebeh v celých percentách. Bez známej veľkosti (alebo pri kompresii, kde
 *  Content-Length udáva veľkosť po zabalení) priebeh nehlási.
 *  EN: Reads the response body and reports the progress in whole percent. Without a known size (or with compression,
 *  where Content-Length is the packed size) it reports no progress. */
export async function readBody(res: Response, progress: (percent: number) => void): Promise<ArrayBuffer> {
  const total = res.headers.get("content-encoding") ? 0 : Number(res.headers.get("content-length"));
  if (!total || !res.body) return res.arrayBuffer();
  const out = new Uint8Array(total), reader = res.body.getReader();
  let got = 0, shown = -1;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (got + value.length > total) throw new Error("the server sent more data than it announced");
    out.set(value, got);
    got += value.length;
    const percent = Math.floor((got / total) * 100);
    if (percent !== shown) progress((shown = percent));
  }
  if (got < total) throw new Error(`the download was cut off at ${shown} %`);
  return out.buffer;
}
