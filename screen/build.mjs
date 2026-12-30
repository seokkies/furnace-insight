// dist/ 를 만든다. node build.mjs [--mood=paper|night] [--out=dist]
import { build } from 'esbuild';
import { cpSync, mkdirSync, writeFileSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = dirname(fileURLToPath(import.meta.url));
const arg = (name, fallback) => process.argv.find((a) => a.startsWith(`--${name}=`))?.split('=')[1] ?? fallback;
const mood = arg('mood', 'paper');
if (!['paper', 'night'].includes(mood)) throw new Error(`--mood=paper|night 만 된다: ${mood}`);
const out = resolve(root, arg('out', 'dist'));
const assets = join(out, 'assets');

mkdirSync(assets, { recursive: true });
await build({
  entryPoints: [join(root, 'src', 'main.js'), join(root, 'src', 'style.css')],
  outdir: assets,
  bundle: true,
  format: 'esm',
  minify: true,
  target: 'es2022',
  define: { MOOD: JSON.stringify(mood) },
  external: ['*.woff2'],
  legalComments: 'eof',
  logLevel: 'warning',
});
cpSync(join(root, 'src', 'index.html'), join(out, 'index.html'));
cpSync(join(root, 'fonts', 'PretendardVariable.woff2'), join(assets, 'PretendardVariable.woff2'));
writeFileSync(join(assets, 'LICENSES.txt'), [
  ['three.js', join(root, 'node_modules', 'three', 'LICENSE')],
  ['Pretendard', join(root, 'fonts', 'LICENSE.txt')],
].map(([name, path]) => `${name}\n\n${readFileSync(path, 'utf8')}`).join('\n\n'));
console.log(`${out} mood=${mood}`);
