"""Own eight temporary SSM tunnels while receiving a prepared stopped-run export."""

import argparse
import json
import re
import socket
import subprocess
import time
from pathlib import Path

from receive_control import receive


def listening(port: int) -> bool:
    """Check whether a local transfer port is accepting connections."""
    with socket.socket() as connection:
        connection.settimeout(0.2)
        return connection.connect_ex(('127.0.0.1', port)) == 0


def pull(args) -> dict:
    """Receive and verify one export, then close only the tunnels created here."""
    ports = range(args.base_port, args.base_port + 8)
    assert not any(listening(port) for port in ports), 'A requested local port is already occupied'
    logs = args.staging.with_name(args.staging.name + '-tunnels')
    logs.mkdir(parents=True, exist_ok=False)
    commands = ['aws', '--profile', args.profile, '--region', args.region, 'ssm']
    processes = []
    try:
        for index, port in enumerate(ports):
            path = logs / f'tunnel-{index}.log'
            with path.open('w') as output:
                process = subprocess.Popen([
                    *commands, 'start-session', '--target', args.instance,
                    '--document-name', 'AWS-StartPortForwardingSession', '--parameters',
                    json.dumps({'portNumber': [str(args.server_port)], 'localPortNumber': [str(port)]}),
                ], stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
            processes.append((process, path))
        deadline = time.monotonic() + 90
        while not all(listening(port) for port in ports):
            for process, path in processes:
                if process.poll() is not None:
                    raise RuntimeError(f'SSM tunnel exited ({process.returncode}); inspect {path}')
            if time.monotonic() >= deadline:
                raise TimeoutError(f'SSM tunnels did not become ready; inspect {logs}')
            time.sleep(1)
        print('Eight authenticated loopback tunnels ready', flush=True)
        return receive(args.repo, args.staging, args.base_port, args.attempt, args.stage, args.run_id)
    finally:
        cleanup = []
        for process, path in processes:
            text = path.read_text()
            match = re.search(r'Starting session with SessionId:\s*(\S+)', text)
            if match:
                result = subprocess.run([*commands, 'terminate-session', '--session-id', match[1]],
                                        capture_output=True, text=True, timeout=30)
                cleanup.append({'session_id': match[1], 'exit_code': result.returncode,
                                'stdout': result.stdout, 'stderr': result.stderr})
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        (logs / 'cleanup.json').write_text(json.dumps(cleanup, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--stage', choices=['probe', 'full'], required=True)
    parser.add_argument('--run-id', default='00-baseline')
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--base-port', type=int, default=16006)
    parser.add_argument('--server-port', type=int, default=6006)
    parser.add_argument('--profile', default='aws-profile')
    parser.add_argument('--region', default='us-east-2')
    parser.add_argument('--instance', default='i-REDACTED')
    result = pull(parser.parse_args())
    print(f'Verified {len(result["files"])} files; temporary SSM tunnels closed', flush=True)
