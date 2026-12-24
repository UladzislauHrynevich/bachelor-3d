/** Chooses how many render requests to keep in flight from the measured round-trip times.
 *  While the time is spent on distance, more requests cost nothing and raise the frame rate. Once the link or the GPU is
 *  the bottleneck, they only wait in a queue: RTT grows, frames per second do not. So: add one while RTT stays near the
 *  lowest seen, step back when it grows, and then try again only after a longer time. */
export class InFlightControl {
  limit = 1;
  private base = Infinity; // lowest RTT, slowly forgotten so that a changed link is noticed
  private rtts: number[] = [];
  private hold = 0; // answers to wait before the next increase
  private rising = true; // no queue seen yet: raise faster

  constructor(private max: number) {}

  reset() { this.limit = 1; this.base = Infinity; this.rtts = []; this.hold = 0; this.rising = true; }

  /** `full`: the limit held back a new pose, i.e. a higher one would be used. */
  add(rtt: number, full: boolean) {
    this.base = Math.min(this.base * 1.001, rtt);
    this.rtts.push(rtt);
    if (this.hold > 0) this.hold--;
    if (this.rtts.length < (this.rising ? this.limit + 1 : Math.max(4, 2 * this.limit))) return; // the first answers after a change were sent before it
    const recent = this.rtts.slice(-Math.max(3, this.limit)).sort((a, b) => a - b);
    const median = recent[recent.length >> 1];
    if (this.limit > 1 && median > 1.3 * this.base + 10) {
      this.limit = median > 1.8 * this.base ? this.limit >> 1 : this.limit - 1;
      this.hold = 40;
      this.rising = false;
    } else if (full && !this.hold && this.limit < this.max) this.limit++;
    this.rtts = [];
  }
}
