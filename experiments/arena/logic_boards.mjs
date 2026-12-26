// Invoke a checked-out board generator without copying its implementation.
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const [folder, spec] = process.argv.slice(2);
const source = file => pathToFileURL(resolve(folder, "src", file)).href;
const { Engine } = await import(source("engine.js"));
const { noGuessLayout } = await import(source("generate.js"));
for (const [tier, height, width, mines, distance, start, count] of JSON.parse(spec)) {
    for (let i = 0; i < count; ++i) {
        const seed = start + i;
        const row = i & 1 ? height - 1 - distance : distance;
        const col = i & 2 ? width - 1 - distance : distance;
        const first = width * row + col;
        const game = new Engine({ height, width, mines, seed });
        const layout = noGuessLayout(game, first);
        process.stdout.write(JSON.stringify({ tier, seed, first, layout }) + "\n");
    }
}
