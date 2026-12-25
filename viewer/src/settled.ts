/** SK: Pre testy: počká, kým sa spracujú všetky zodpovedané požiadavky. Pevná pauza na pomalom počítači nestačí.
 *  EN: For tests: waits until all answered requests are processed. A fixed pause is not enough on a slow computer.
 *  `unanswered`: počet požiadaviek bez odpovede / number of requests without an answer */
export async function settled(client: object, unanswered: () => number) {
  const end = performance.now() + 5000;
  while ((client as { busy: number }).busy !== unanswered()) {
    if (performance.now() > end) throw new Error("the requests did not finish in 5 s");
    await new Promise((r) => setTimeout(r, 1));
  }
}
