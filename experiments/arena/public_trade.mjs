// Node 24 resolution of the upstream TypeScript's relative extensionless imports.
// The solver receives only a public cell vector and the total number of mines.
import { registerHooks } from "node:module";
import { existsSync } from "node:fs";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { resolve } from "node:path";

const base = pathToFileURL(resolve(process.argv[2]) + "/");
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier.startsWith(".") && context.parentURL?.startsWith(base.href)) {
      for (const suffix of [".ts", "/index.ts"]) {
        const candidate = new URL(specifier + suffix, context.parentURL);
        if (candidate.href.startsWith(base.href) && existsSync(candidate)) {
          return { shortCircuit: true, url: candidate.href };
        }
      }
    }
    return nextResolve(specifier, context);
  },
});

const { solve } = await import(new URL("solver/index.ts", base));
const { policyNamed } = await import(new URL("policy/index.ts", base));
const { createRng } = await import(new URL("rng.ts", base));
const policy = policyNamed("trade-corner").guess;
let random;
for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  const [data, stream] = line.split(" ");
  if (stream !== undefined) random = createRng(Number(stream));
  if (!random || data.length !== 480 || /[^0-9]/.test(data) || !/[0-8]/.test(data))
    throw new Error("need a visible 16-by-30 position after the first click");
  const cells = Int8Array.from(data, (d) => d === "9" ? -1 : Number(d));
  const view = { rows: 16, cols: 30, mines: 99, cells };
  const solver = solve(view);
  if (solver.status === "inconsistent") throw new Error("inconsistent public clues");
  const flags = (solver.status === "partial" ? 2 : 0) + Number(!solver.safe.length);
  const decisions = solver.safe.length ? solver.safe : [policy({ view, solver, random })];
  if (decisions.some((i) => cells[i] !== -1)) throw new Error("invalid selection");
  process.stdout.write(flags + " " + decisions.join(" ") + "\n");
}
