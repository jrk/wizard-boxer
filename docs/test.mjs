// Parity check: run the detector code embedded in index.html under Node and compare it with the
// scikit-learn scores that build_model.py saved in test_vectors.json.
//
//   node docs/test.mjs
import fs from "node:fs";
import zlib from "node:zlib";

const here = new URL(".", import.meta.url);
const html = fs.readFileSync(new URL("index.html", here), "utf8");
const core = html.match(/\/\* core:start[\s\S]*?\/\* core:end \*\//)?.[0];
if (!core) throw new Error("core block not found in index.html");
const api = new Function(`${core}\nreturn { initModel, analyze, aggregate, passages, scoreText, markdownToText, readerArticle };`)();

const buf = zlib.gunzipSync(fs.readFileSync(new URL("bow.bin.gz", here)));
const model = api.initModel(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
const vectors = JSON.parse(fs.readFileSync(new URL("test_vectors.json", here), "utf8"));

let worst = 0, windows = 0, failures = 0;
const t0 = performance.now();
for (const [i, v] of vectors.entries()) {
  const got = api.analyze(v.text);
  const same = got.nWords === v.n_words && got.windows.length === v.windows.length &&
    got.windows.every((w, k) => w.start === v.windows[k][0] && w.end === v.windows[k][1]);
  if (!same) {
    failures++;
    console.error(`vector ${i}: window layout differs (${got.nWords} words, ${got.windows.length} windows; expected ${v.n_words}, ${v.windows.length})`);
    continue;
  }
  for (const [k, w] of got.windows.entries()) {
    const diff = Math.abs(w.p - v.windows[k][2]);
    worst = Math.max(worst, diff);
    windows++;
    if (diff > 2e-4) { failures++; console.error(`vector ${i} window ${k}: ${w.p} vs scikit-learn ${v.windows[k][2]}`); }
  }
  // Passages must tile the text: no overlap, only whitespace between them.
  let at = v.text.search(/\S/);
  for (const part of api.passages(v.text)) {
    if (part.start !== at || part.end <= part.start) { failures++; console.error(`vector ${i}: bad passage at ${part.start}`); break; }
    at = part.end + v.text.slice(part.end).search(/\S|$/);
  }
  if (at !== v.text.length && v.text.slice(at).trim()) { failures++; console.error(`vector ${i}: passages stop at ${at}`); }
}
const ms = performance.now() - t0;
console.log(`${model.name}: ${vectors.length} texts, ${windows} windows, max |page - scikit-learn| = ${worst.toExponential(2)} (${ms.toFixed(0)} ms)`);

// Jina Reader replies: Markdown is reduced to prose, in both the JSON and the plain-text reply shapes.
const md = [
  "# A Heading", "", "By *Some Author* | [Home](https://x.test/) | ![logo](https://x.test/a_b.png)", "",
  "First **bold** paragraph with a [link (with parens)](https://x.test/a_(b)) and `code`, plus snake_case_name and 2 * 3 * 4.", "",
  "> A quoted line", "", "- item one", "* item two", "1. item three", "", "---", "",
  "```js", "const x = 1;", "```", "", "| a | b |", "| --- | :-: |", "| 1 | 2 |", "", "Escaped \\* star and _emphasis_ here.<br>", "", "", "", "Last.",
].join("\n");
const prose = [
  "A Heading", "", "By Some Author   Home", "",
  "First bold paragraph with a link (with parens) and code, plus snake_case_name and 2 * 3 * 4.", "",
  "A quoted line", "", "item one", "item two", "item three", "", "  a   b", "", "  1   2", "", "Escaped * star and emphasis here.", "", "Last.",
].join("\n");
const cases = [
  [JSON.stringify({ code: 200, data: { title: " The Title ", content: md } }), "The Title"],
  [`Title: The Title\n\nURL Source: https://x.test/\n\nPublished Time: 2020-01-01\n\nMarkdown Content:\n${md}`, "The Title"],
  [md, ""],
];
for (const [body, title] of cases) {
  const got = api.readerArticle(body);
  if (got.title !== title || got.text !== prose) { failures++; console.error("readerArticle mismatch:\n" + JSON.stringify(got, null, 1)); }
}

if (failures) { console.error(`${failures} failure(s)`); process.exit(1); }
console.log("ok");
