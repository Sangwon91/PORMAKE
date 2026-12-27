// Run from the root of the checkout. A loop in WebAssembly also stops Node's
// event loop, so a different process must enforce the time limit.
import { fork } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { loadPyodide } from 'pyodide';

const require = createRequire(import.meta.url);

// To upgrade, change the exact Pyodide version in package.json and refresh
// package-lock.json. Take wheel names and hashes from that release's own lock.
const { packages } = require('pyodide/pyodide-lock.json');
const { version } = require('pyodide/package.json');
const wheels = [
  'numpy', 'scipy', 'networkx', 'sympy', 'mpmath',
  'pytest', 'packaging', 'pluggy', 'iniconfig', 'pygments',
].map(name => {
  const { file_name, sha256 } = packages[name];
  return { url: `https://cdn.jsdelivr.net/pyodide/v${version}/full/${file_name}`, sha256 };
});
// ASE is pure Python and not in Pyodide. Update the URL and SHA-256 together from PyPI.
wheels.push({
  url: 'https://files.pythonhosted.org/packages/a8/f1/ba6f50c7a3e2735094326f9f73fdf96c58b32974c670a3789724d74d61ba/ase-3.30.0-py3-none-any.whl',
  sha256: '09b3d209e8da4304af1102e1b9a5a62a12fb973e6a4cc2f5b4dec553e37301b2',
});

async function download({ url, sha256 }) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} fetching ${url}`);
  const data = new Uint8Array(await response.arrayBuffer());
  if (createHash('sha256').update(data).digest('hex') !== sha256) {
    throw new Error(`Wrong SHA-256 for ${url}`);
  }
  return data;
}

async function run() {
  const python = await loadPyodide();
  const extractDir = python.runPython('import site; site.getsitepackages()[0]');
  for (const data of await Promise.all(wheels.map(download))) {
    python.unpackArchive(data, 'whl', { extractDir });
  }
  python.FS.mkdir('/repo');
  python.mountNodeFS('/repo', process.cwd());
  return python.runPython(readFileSync(new URL('suite.py', import.meta.url), 'utf8'));
}

if (process.send) {
  try {
    const status = await run();
    process.exitCode = status === 0 ? 0 : 1;
    process.send('finished');
  } catch (error) {
    console.error(error);
    process.exitCode = 1;
  }
} else {
  const child = fork(new URL(import.meta.url));
  let finished = false;
  let timer;
  function stop(reason) {
    console.error(`Pyodide timed out: ${reason}`);
    child.kill('SIGKILL');
  }
  const limit = setTimeout(stop, 240_000, '240 s for the suite');
  child.on('message', message => {
    clearTimeout(timer);
    finished = message === 'finished';
    if (!finished) timer = setTimeout(stop, 30_000, `30 s for ${message}`);
  });
  child.on('exit', (code, signal) => {
    clearTimeout(timer);
    clearTimeout(limit);
    if (!finished) console.error(`Pyodide ended early (${signal ?? code})`);
    process.exitCode = finished ? (code ?? 1) : 1;
  });
}
