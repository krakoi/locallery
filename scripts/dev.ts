import { backendCommand } from './python';

const args = Bun.argv.slice(2);
// This first run also asks for a folder when none is configured yet.
const configProcess = Bun.spawn(
  backendCommand(['--print-config', '--select-library', ...args]),
  { stdin: 'inherit', stdout: 'pipe', stderr: 'inherit' },
);
const output = await new Response(configProcess.stdout).text();
if (await configProcess.exited) {
  throw new Error('Could not load Python backend configuration');
}
const config = JSON.parse(output.trim().split('\n').at(-1)!);
const backend = Bun.spawn(['bun', 'scripts/start.ts', '--reload', ...args], {
  stdin: 'inherit',
  stdout: 'inherit',
  stderr: 'inherit',
});
const frontend = Bun.spawn(['bun', 'x', 'vite', '--host', '127.0.0.1'], {
  env: {
    ...process.env,
    LOCALLERY_BACKEND: `http://${config.host}:${config.port}`,
  },
  stdout: 'inherit',
  stderr: 'inherit',
});
function stop() {
  backend.kill();
  frontend.kill();
  process.exit();
}
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
await Promise.race([backend.exited, frontend.exited]);
stop();
