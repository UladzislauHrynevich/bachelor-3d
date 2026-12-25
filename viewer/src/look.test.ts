// SK: Samokontrola look.ts a avatar.ts: predvolená citlivosť myši, rozsah, smajlík v mene.
// EN: Self-check for look.ts and avatar.ts: default mouse sensitivity, range, emoji in the name.
import assert from "node:assert/strict";
import { DEG_PER_PX, sensitivity } from "./look.ts";
import { FACES, faceOf, plainName, withFace } from "./avatar.ts";

// SK: bez nastavenia sa kamera otáča ako v doterajších testoch prehliadania
// EN: without a setting the camera turns as in the viewing tests so far
assert.equal(DEG_PER_PX * sensitivity(null), 0.2);
assert.deepEqual(["", " ", "abc", "0", "-2", "0.5", "2", "0.001", "99"].map(sensitivity), [1, 1, 1, 1, 1, 0.5, 2, 0.1, 5]);

assert.deepEqual([faceOf("jana"), faceOf("🦊 Jana"), faceOf("Šimon"), faceOf(""), faceOf("🦊")], ["J", "🦊", "Š", "?", "🦊"]);
assert.deepEqual([plainName("🦊 Jana"), plainName("Jana"), plainName("🦊")], ["Jana", "Jana", ""]);
assert.equal(faceOf("7up"), "7"); // číslica nie je smajlík / a digit is not an emoji
assert.equal(withFace("Jana", "🦊"), "🦊 Jana");
assert.equal(withFace("🦊 Jana", "🤖"), "🤖 Jana");
assert.equal(withFace("🦊 Jana", "🦊"), "Jana");
assert.equal(withFace("", "🤖"), "🤖");
for (const f of FACES) assert.equal(faceOf(withFace("x", f)), f);
console.log("look.ts, avatar.ts: ok");
