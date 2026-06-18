#!/usr/bin/env python3
"""TeamCity deploy orchestrator — no remote script needed on servers.

Steps run by this script:
  1. Read host.properties locally → resolve target hosts
  2. SCP tarball to each host     → /tmp/<tarball>
  3. SSH: mkdir deploy directory  → <deploy-base>/<type>/<service>/
  4. SSH: extract tarball         → <deploy-base>/<type>/<service>/
  5. SSH: cleanup /tmp tarball

Usage:
    python deploy.py \\
        --app         TDVDS \\
        --service     trade-service \\
        --type        service \\
        --tarball     build/trade-service.tgz

    # different app, different type — no code change needed
    python deploy.py \\
        --app         INFOP \\
        --service     refdata-service \\
        --type        loader \\
        --tarball     build/refdata-loader.tgz \\
        --deploy-base /opt/apps

Env (or pass as args):
    SSH_KEY_PATH    path to SSH private key       (default: ~/.ssh/id_rsa)
    SSH_USER        SSH login user                (default: deploy)
    DATA_DIR        local data directory          (default: ./data)
    REMOTE_TMP_DIR  staging dir on servers        (default: /tmp)
    DEPLOY_BASE     base deploy path on servers   (default: /apps)
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

from dotenv import load_dotenv

load_dotenv()


# --------------------------------------------------------------------------- #
# Host resolution — reads local host.properties, no API call
# --------------------------------------------------------------------------- #
def resolve_hosts(app: str, service: str, data_dir: str) -> list[str]:
    props_path = pathlib.Path(data_dir) / app / "host.properties"
    if not props_path.exists():
        raise FileNotFoundError(f"host.properties not found: {props_path}")

    all_hosts: list[str] = []
    service_hosts: list[str] = []

    with open(props_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("!") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            all_hosts.append(value)
            if key.startswith(f"{service}."):
                service_hosts.append(value)

    if service_hosts:
        return service_hosts

    # envcfg is a cross-cutting config package — deploy to every host in the app
    if service == "envcfg":
        if not all_hosts:
            raise ValueError(f"No hosts found in {props_path}")
        print(f"[deploy] envcfg — deploying to all {len(all_hosts)} hosts in {app}")
        return all_hosts

    raise ValueError(
        f"No host entries found for service='{service}' in {props_path}. "
        f"Expected keys like '{service}.SERVER01=hostname'."
    )


# --------------------------------------------------------------------------- #
# SSH / SCP helpers
# --------------------------------------------------------------------------- #
def _ssh_opts(key_path: str) -> list[str]:
    return ["-i", key_path, "-o", "StrictHostKeyChecking=no", "-o", "BatchMode=yes"]


def _run(cmd: list[str], label: str) -> None:
    print(f"  [{label}] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def scp(local: str, host: str, user: str, key_path: str, remote_path: str) -> None:
    _run(["scp"] + _ssh_opts(key_path) + [local, f"{user}@{host}:{remote_path}"], "scp")


def ssh(host: str, user: str, key_path: str, command: str) -> None:
    _run(["ssh"] + _ssh_opts(key_path) + [f"{user}@{host}", command], "ssh")


# --------------------------------------------------------------------------- #
# Deploy to one host
# --------------------------------------------------------------------------- #
def _version_from(tarball: str) -> str:
    """Derive version label from tarball filename.
    trade-service-1.2.3.tgz  → trade-service-1.2.3
    trade-service-1.2.3.tar.gz → trade-service-1.2.3
    """
    stem = pathlib.Path(tarball).stem          # strips last extension
    if stem.endswith(".tar"):                   # handle .tar.gz double extension
        stem = pathlib.Path(stem).stem
    return stem


def deploy_to_host(
    host: str,
    user: str,
    key_path: str,
    service: str,
    service_type: str,
    local_tarball: str,
    remote_tmp: str,
    deploy_base: str,
    build_version: str,
) -> None:
    filename     = pathlib.Path(local_tarball).name
    remote_tgz   = f"{remote_tmp}/{filename}"
    base_dir     = f"{deploy_base}/{service_type}/{service}"
    version_dir  = f"{base_dir}/{build_version}"
    latest_link  = f"{base_dir}/latest"

    # --- stop service (uncomment and adapt to your init system) ---
    # ssh(host, user, key_path, f"systemctl stop {service}")

    # --- copy tarball to server ---
    print(f"  [copy]    {local_tarball} → {host}:{remote_tgz}")
    scp(local_tarball, host, user, key_path, remote_tgz)

    # --- create versioned directory (only if it doesn't already exist) ---
    ssh(host, user, key_path, f"mkdir -p {version_dir}")

    # --- extract into versioned directory ---
    ssh(host, user, key_path, f"tar xzf {remote_tgz} -C {version_dir}")

    # --- point latest symlink at new version ---
    ssh(host, user, key_path, f"ln -sfn {version_dir} {latest_link}")

    # --- cleanup: keep current + 1 backup, remove anything older ---
    # ls -1 lists all entries; grep removes 'latest' symlink; sort orders by name;
    # head -n -2 prints everything EXCEPT the 2 newest; xargs rm removes the rest.
    ssh(host, user, key_path,
        f"cd {base_dir} && "
        f"ls -1 | grep -v '^latest$' | sort | head -n -2 | xargs -r rm -rf")

    # --- cleanup staging tarball ---
    ssh(host, user, key_path, f"rm -f {remote_tgz}")

    # --- start service (uncomment and adapt to your init system) ---
    # ssh(host, user, key_path, f"systemctl start {service}")

    print(f"  [ok]      {host}:{latest_link} → {version_dir}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deploy a service artifact to all its hosts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--app",      required=True,
                        help="App name (folder under data/), e.g. TDVDS")
    parser.add_argument("--service",  required=True,
                        help="Service prefix in host.properties, e.g. trade-service")
    parser.add_argument("--type",     required=True,
                        help="Service type, e.g. loader, service, engine, batch — any value")
    parser.add_argument("--tarball",  required=True,
                        help="Path to the built .tgz artifact")
    parser.add_argument("--data-dir",
                        default=os.environ.get("DATA_DIR", "./data"),
                        help="Local data directory containing host.properties")
    parser.add_argument("--ssh-user",
                        default=os.environ.get("SSH_USER", "deploy"),
                        help="SSH login username")
    parser.add_argument("--ssh-key",
                        default=os.environ.get("SSH_KEY_PATH",
                                               str(pathlib.Path.home() / ".ssh/id_rsa")),
                        help="Path to SSH private key")
    parser.add_argument("--remote-tmp",
                        default=os.environ.get("REMOTE_TMP_DIR", "/tmp"),
                        help="Staging directory on remote servers")
    parser.add_argument("--deploy-base",
                        default=os.environ.get("DEPLOY_BASE", "/apps"),
                        help="Base deploy path on remote servers")
    parser.add_argument("--build-version",
                        default=None,
                        help="Version label for the deploy directory. "
                             "Defaults to the tarball filename stem "
                             "(e.g. trade-service-1.2.3 from trade-service-1.2.3.tgz)")
    args = parser.parse_args()

    tarball = pathlib.Path(args.tarball)
    if not tarball.exists():
        print(f"error: tarball not found: {tarball}", file=sys.stderr)
        return 1

    if not pathlib.Path(args.ssh_key).exists():
        print(f"error: SSH key not found: {args.ssh_key}", file=sys.stderr)
        return 1

    build_version = args.build_version or _version_from(str(tarball))

    # Step 1 — resolve hosts from local host.properties
    print(f"\n[deploy] app={args.app}  service={args.service}  type={args.type}")
    print(f"[deploy] tarball={tarball}  version={build_version}  deploy-base={args.deploy_base}")
    try:
        hosts = resolve_hosts(args.app, args.service, args.data_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"[deploy] {len(hosts)} host(s): {', '.join(hosts)}")

    # Steps 2-5 — scp + extract on every resolved host
    failed: list[str] = []
    for host in hosts:
        print(f"\n[deploy] → {host}")
        try:
            deploy_to_host(
                host=host,
                user=args.ssh_user,
                key_path=args.ssh_key,
                service=args.service,
                service_type=args.type,
                local_tarball=str(tarball),
                remote_tmp=args.remote_tmp,
                deploy_base=args.deploy_base,
                build_version=build_version,
            )
        except subprocess.CalledProcessError as exc:
            print(f"  [FAIL] {host}: exit code {exc.returncode}", file=sys.stderr)
            failed.append(host)

    # Summary
    print(f"\n[deploy] ── summary ──────────────────────────────")
    print(f"[deploy] total={len(hosts)}  ok={len(hosts) - len(failed)}  failed={len(failed)}")
    if failed:
        print(f"[deploy] FAILED: {', '.join(failed)}", file=sys.stderr)
        return 1
    print(f"[deploy] all hosts deployed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
