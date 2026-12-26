// Reads the library's container: a JSON head and typed arrays.
const KIND = { f4: Float32Array, i4: Int32Array, u4: Uint32Array, i2: Int16Array, u2: Uint16Array, i1: Int8Array, u1: Uint8Array };
export async function readPack(url) {
  const r = await fetch(url); if (!r.ok) throw Error(`${url}: ${r.status}`);
  const raw = await r.arrayBuffer(), n = new Uint32Array(raw, 0, 1)[0], head = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 8, n))), data = {};
  for (const [k, a] of Object.entries(head.arrays)) data[k] = new KIND[a.kind](raw, 8 + n + a.at, a.count);
  return { ...head, ...data };
}
