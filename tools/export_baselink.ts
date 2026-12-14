// Export the real SpiRob base link (with cone cuts) as STL, headless.
// Usage: npx tsx export_baselink.ts <thickness_ratio> <out.stl> [cone1] [cone2]
// Omitted or empty cone arguments keep the tool defaults (cone1 5 deg, clamped
// to what the thickness allows; cone2 15 deg). Before 2026-12-11 an empty
// argument was read as 0.
import { writeFileSync } from "node:fs";
import opencascade from "replicad-opencascadejs";
import { setOC } from "replicad";
import { baselinkSolid, makeContext } from "./src/cad/cad";
import { defaultParams } from "./src/core/params";
import { resolve } from "./src/core/state";

const [ratio, out, c1, c2] = process.argv.slice(2);
setOC((await opencascade()) as never);
const p0 = { ...defaultParams(), a: 4.95, b: 0.1764, dtheta_deg: 30, theta_max_pi: 6, p: 0.5 } as any;
let { params, design } = resolve(p0) as any;
const over: any = { ...p0, extrusion: Number(ratio) * design.baseSize };
if (c1 !== undefined && c1 !== "") over.cone_angle1 = Number(c1);
if (c2 !== undefined && c2 !== "") over.cone_angle2 = Number(c2);
({ params, design } = resolve(over) as any);
const ctx = makeContext(params, () => {});
const solid = baselinkSolid(ctx)!;
const m = solid.mesh({ tolerance: 0.05, angularTolerance: 0.1 });
const v = m.vertices, t = m.triangles;
const buf = Buffer.alloc(84 + 50 * (t.length / 3));
buf.write("spirob baselink (OpenSpiRobs web CAD)", 0);
buf.writeUInt32LE(t.length / 3, 80);
for (let i = 0; i < t.length / 3; i++) {
  const o = 84 + 50 * i;
  for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) buf.writeFloatLE(v[t[3 * i + k] * 3 + j], o + 12 + 12 * k + 4 * j);
}
writeFileSync(out, buf);
console.log(JSON.stringify({ baseSize: design.baseSize, length: design.length, extrusion: params.extrusion,
  cone1: params.cone_angle1, cone2: params.cone_angle2, units: design.primary.length, triangles: t.length / 3 }));
