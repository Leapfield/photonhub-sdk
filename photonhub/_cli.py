"""The ``photonhub`` console command.

`pip install photonhub` gives you the client; the solver engine is a separate,
invitation-gated download. These subcommands are how it gets onto a machine
that has no browser and no package manager, and how you find out which binary
is actually being used when something looks wrong.
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from . import solver_install

_INFO_TIMEOUT_S = 30.0


def _print_record(record: dict, *, verb: str) -> None:
    print(f"{verb} {record['path']}")
    described = [f"{k} {record[k]}" for k in ("version", "git_sha", "platform")
                 if record.get(k)]
    if described:
        print("  " + ", ".join(described))
    print("  Nothing else to set: the client finds this automatically.")


def _install(args) -> int:
    if bool(args.url) == bool(args.archive):
        print("photonhub install-solver: give exactly one of --url or --archive",
              file=sys.stderr)
        return 2
    if not args.sha256:
        # Said before anything is unpacked, so it can be acted on.
        print("photonhub install-solver: no --sha256 given, so nothing can "
              "confirm this is the archive we published.", file=sys.stderr)
    try:
        if args.url:
            record = solver_install.install_url(
                args.url, expected_sha256=args.sha256, force=args.force)
        else:
            record = solver_install.install_archive(
                args.archive, expected_sha256=args.sha256, force=args.force)
    except (solver_install.SolverInstallError, OSError) as exc:
        print(f"photonhub install-solver: {exc}", file=sys.stderr)
        return 1
    _print_record(record, verb="Installed")
    if not args.sha256:
        if "provenance" in record.get("checked", []):
            print("  Checked against the archive's own provenance.json only, "
                  "which catches a truncated download.", file=sys.stderr)
        else:
            print("  The archive carried no provenance.json, so its contents "
                  "were not checked at all.", file=sys.stderr)
    return 0


def _link(args) -> int:
    try:
        record = solver_install.link_solver(args.path)
    except (solver_install.SolverInstallError, OSError) as exc:
        print(f"photonhub link-solver: {exc}", file=sys.stderr)
        return 1
    _print_record(record, verb="Using")
    return 0


def _run_info(found) -> int:
    from .runners.phsolver import _solver_subprocess_env

    try:
        proc = subprocess.run(
            [str(found), "info"], capture_output=True, text=True,
            timeout=_INFO_TIMEOUT_S, env=_solver_subprocess_env())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"photonhub which-solver: could not run `{found} info`: {exc}",
              file=sys.stderr)
        return 1
    if proc.returncode != 0:
        print(f"photonhub which-solver: `{found} info` exited "
              f"{proc.returncode}: {proc.stderr.strip()[:400]}", file=sys.stderr)
        return 1
    print(proc.stdout.strip())
    return 0


def _stale_reason(record: dict) -> str:
    """Why a recorded binary cannot be used: gone, or present but not runnable."""
    from pathlib import Path

    return "is not executable" if Path(record["path"]).exists() else "is missing"


def _warn_if_writable_by_others() -> None:
    for path in solver_install.writable_by_others():
        print(f"photonhub which-solver: warning: {path} is writable by other "
              "users, who could change which solver runs. Run "
              f"`chmod go-w {path}`.", file=sys.stderr)


def _which(args) -> int:
    from ._env import env
    from .runners.phsolver import _source_match_required, find_solver

    _warn_if_writable_by_others()
    try:
        found = find_solver()
    except Exception as exc:  # a bad override should explain itself, not traceback
        print(f"photonhub which-solver: {exc}", file=sys.stderr)
        return 1
    stale = solver_install.stale_record()
    record = solver_install.installed_record()
    notes = []
    if stale:
        notes.append(f"the recorded solver {stale['path']} {_stale_reason(stale)}, "
                     "so it was skipped. Install again, or run "
                     "`photonhub uninstall-solver`.")
    elif (record and record["path"] != str(found) and not env("SOLVER")
          and _source_match_required()):
        notes.append(f"the recorded solver {record['path']} was skipped because "
                     "PHOTONHUB_REQUIRE_SOURCE_MATCH=1 and it was not built from "
                     "this source tree.")
    if found is None:
        print("No solver found.")
        for note in notes:
            print(f"  note: {note}")
        print("  Sign in with `photonhub login`, then run `photonhub install`. For an "
              "archive or link you already have, use `photonhub install-solver`, or "
              "point at an existing binary with `photonhub link-solver <path>`.")
        return 1
    if env("SOLVER"):
        source = "$PHOTONHUB_SOLVER"
    elif record and record["path"] == str(found):
        how = "link-solver" if record.get("source") == "link" else "install-solver"
        source = f"recorded by `photonhub {how}`"
    else:
        source = "found on PATH or in a source checkout"
    print(f"{found}")
    print(f"  selected via: {source}")
    for note in notes:
        print(f"  note: {note}")
    if args.info:
        return _run_info(found)
    return 0


def _uninstall(args) -> int:
    try:
        forgot = solver_install.uninstall()
    except OSError as exc:
        print(f"photonhub uninstall-solver: {exc}", file=sys.stderr)
        return 1
    if forgot:
        print("Forgot the recorded solver. The files were left in place.")
        return 0
    print("No solver was recorded.")
    return 0


def _default_license_service() -> str:
    """The service of the last activation, else of the sign-in, else the
    production service."""
    from . import _signin, local_license
    try:
        return local_license.service_url()
    except local_license.LicenseError:
        pass
    return _signin.signed_in_service() or _signin.default_service()


def _license(args) -> int:
    from . import local_license
    from .runners.phsolver import find_solver
    try:
        solver = find_solver()
        if solver is None:
            raise local_license.LicenseError("Install the local solver first.")
        if args.license_action == "status":
            result = local_license.status(solver)
            from datetime import datetime, timezone
            expiry = datetime.fromtimestamp(result["expires_at"], timezone.utc).isoformat()
            print(f"Local solver license valid until {expiry} (installation {result['installation_id']}).")
            from ._signin import plan_text
            # Only the plan recorded for this license's service and account.
            plan = local_license.saved_entitlement(_default_license_service(),
                                                   account_id=result.get("account_id"))
            print(f"Local CPU: {plan_text(plan)}.")
        else:
            service = args.service or _default_license_service()
            token, from_sign_in = local_license.credential_with_source(service)
            if args.license_action == "deactivate":
                local_license.deactivate(service, token)
                local_license.forget_credential(service)
                print("Local solver installation deactivated.")
            else:
                # A license from a credential other than the sign-in's
                # belongs to no sign-in: a logout with none saved keeps it.
                result = local_license.activate(solver, service, token,
                                                renew=args.license_action == "renew",
                                                explicit=not from_sign_in)
                if args.remember and from_sign_in:
                    # The sign-in renews this license on its own and revokes
                    # its credential at logout; a remembered copy would outlive
                    # it and make the sign-in's license look explicit.
                    print("Not remembered: this is the sign-in's own credential, and the sign-in renews "
                          "this license on its own.")
                elif args.remember:
                    local_license.remember_credential(service, token)
                print("Local solver license activated." if args.license_action == "activate"
                      else "Local solver license renewed.")
                from ._signin import plan_text
                print(f"Local CPU: {plan_text((result or {}).get('entitlement'))}.")
        return 0
    except (local_license.LicenseError, OSError) as exc:
        print(f"photonhub license: {exc}", file=sys.stderr)
        return 1


def _login(args) -> int:
    from . import _signin, local_license
    try:
        result = _signin.login(args.service, open_browser=not args.no_browser)
    except _signin.SignInCancelled as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 130
    except (_signin.SignInError, local_license.LicenseError, OSError) as exc:
        print(f"photonhub login: {exc}", file=sys.stderr)
        return 1
    print("")
    for line in result["lines"]:
        print(line)
    for line in result["warnings"]:
        print(f"photonhub login: {line}", file=sys.stderr)
    return 0


def _logout(args) -> int:
    from . import _signin, local_license
    try:
        return 0 if _signin.logout(local=args.local) else 1
    except _signin.SignInCancelled as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 130
    except (_signin.SignInError, local_license.LicenseError, OSError) as exc:
        print(f"photonhub logout: {exc}", file=sys.stderr)
        return 1


def _whoami(args) -> int:
    from . import _signin
    try:
        signed_in = _signin.whoami()
    except (_signin.SignInError, OSError) as exc:
        print(f"photonhub whoami: {exc}", file=sys.stderr)
        return 1
    if signed_in:
        from . import _upgrade
        note = _upgrade.solver_note()  # silent on any failure, at most 5 s
        if note:
            print(note)
    return 0 if signed_in else 1


def _sha256_argument(text: str) -> str:
    digest = text.strip().lower()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise argparse.ArgumentTypeError("expected 64 hexadecimal characters")
    return digest


def _run_upgrade(args) -> int:
    """``photonhub upgrade`` and its second name, ``photonhub install``."""
    from . import _signin, _upgrade
    name = f"photonhub {args.command}"
    try:
        return _upgrade.upgrade(check=args.check, accept_terms=args.accept_terms,
                                solver_only=args.solver_only,
                                accepted_terms_sha256=args.accepted_terms_sha256,
                                command=args.command)
    except (KeyboardInterrupt, _signin.SignInCancelled):
        print(f"\n{name}: cancelled.", file=sys.stderr)
        return 130
    except (_upgrade.UpgradeError, _signin.SignInError, solver_install.SolverInstallError,
            OSError) as exc:
        print(f"{name}: {exc}", file=sys.stderr)
        return 1


_UPGRADE_EPILOG = ("Needs `photonhub login` and local solver access. The terms that come with "
                   "the solver are shown the first time and whenever they change, and must be "
                   "accepted before it is installed. `photonhub install` and `photonhub upgrade` "
                   "are one command; `install-solver` installs an archive or link you already "
                   "have.")


def _add_upgrade_parser(subcommands, name: str, *, help: str, description: str):
    """One parser for ``upgrade`` and ``install``: the same options, handler
    and exit codes under both names."""
    command = subcommands.add_parser(name, help=help, description=description,
                                     epilog=_UPGRADE_EPILOG)
    command.add_argument("--check", action="store_true",
                         help="only say what would change")
    command.add_argument("--accept-terms", action="store_true",
                         help="accept the solver's terms without a prompt, as "
                              "needed off a terminal")
    command.add_argument("--solver-only", action="store_true",
                         help="leave the client as it is and move only the solver")
    # The new client's half of a client move: the digest of the terms the
    # old client had shown and accepted. With --solver-only, a stable
    # contract from 0.1.9 on (the re-run always names `upgrade`).
    command.add_argument("--accepted-terms-sha256", type=_sha256_argument,
                         help=argparse.SUPPRESS)
    command.set_defaults(func=_run_upgrade)
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photonhub",
        description="PhotonHub client utilities. The solver engine is a "
                    "separate, invitation-gated download.")
    subcommands = parser.add_subparsers(dest="command")

    install = subcommands.add_parser(
        "install-solver",
        help="download or unpack the solver engine and start using it",
        description="Unpack a solver archive into a managed directory and "
                    "record it, so no environment variable is needed.",
        epilog="If the link needs a bearer credential, put it in "
               "$PHOTONHUB_SOLVER_TOKEN rather than on the command line. It is "
               "sent only to the host in --url, never across a redirect, and "
               "every redirect must stay on https.")
    source = install.add_argument_group("where the archive comes from")
    source.add_argument("--url", help="link issued for you, normally short-lived")
    source.add_argument("--archive", help="an archive already on this machine")
    install.add_argument(
        "--sha256", help="the digest published with the archive, or the line "
                         "of its .sha256 file; pass it whenever you have it")
    install.add_argument("--force", action="store_true",
                         help="replace an install of the same version")
    install.set_defaults(func=_install)

    link = subcommands.add_parser(
        "link-solver", help="use a solver you already unpacked, where it is",
        description="Record an existing solver binary without copying it.")
    link.add_argument("path", help="the phsolver binary, or the directory holding it")
    link.set_defaults(func=_link)

    which = subcommands.add_parser(
        "which-solver", help="show which solver the client will run, and why")
    which.add_argument(
        "--info", action="store_true",
        help="also run the solver's `info` and print its build description")
    which.set_defaults(func=_which)

    forget = subcommands.add_parser(
        "uninstall-solver", help="forget the recorded solver, leaving the files")
    forget.set_defaults(func=_uninstall)

    login = subcommands.add_parser(
        "login", help="sign in through your browser, for cloud and local runs",
        description="Show a short code to approve in a browser on any device. "
                    "The sign-in is saved for this computer, so ph.cloud and "
                    "local runs need no key, and the local solver's license "
                    "renews itself.",
        epilog="PHOTONHUB_API_KEY and PHOTONHUB_URL, when set, still take "
               "priority over the sign-in, so CI and clusters keep using a "
               "scoped key.")
    login.add_argument("--service", help="the PhotonHub service origin, when "
                                         "not the production service")
    login.add_argument("--no-browser", action="store_true",
                       help="only print the address and code; open no browser")
    login.set_defaults(func=_login)

    logout = subcommands.add_parser(
        "logout", help="end this computer's sign-in and revoke its credentials",
        description="Remove this computer's local solver license, unless "
                    "Workbench is still signed in, and the saved sign-in; then "
                    "free this computer's installation, revoke the sign-in's "
                    "cloud key and local solver credential and sign out on the "
                    "service. This computer is signed out first, so it is "
                    "signed out even when the service cannot be reached or the "
                    "command is stopped: run `photonhub logout` again later to "
                    "finish the sign-out there.")
    logout.add_argument("--local", action="store_true",
                        help="sign out on this computer only, contacting no "
                             "service, and forget unfinished sign-outs; the "
                             "sign-in stays valid on the service until it "
                             "expires, and this computer's installation is not "
                             "freed")
    logout.set_defaults(func=_logout)

    whoami = subcommands.add_parser(
        "whoami", help="show the saved sign-in and the local solver license",
        description="Read the saved sign-in and this computer's license "
                    "without starting a run. With local solver access and the "
                    "sign-in kept in a file rather than the system keyring, "
                    "also ask the service, for at most 5 seconds, whether a "
                    "newer solver is available; nothing is said about it when "
                    "the service does not answer.")
    whoami.set_defaults(func=_whoami)

    _add_upgrade_parser(
        subcommands, "upgrade",
        help="move the client and the local solver to the version your account "
             "is offered",
        description="Ask the PhotonHub service which client and solver this "
                    "account should run, move the client with pip in this "
                    "Python environment, then download, check and install the "
                    "solver. Nothing moves to an older version, and the "
                    "previous solver is kept.")
    _add_upgrade_parser(
        subcommands, "install",
        help="install, or upgrade to, the solver and client version your "
             "account's service names",
        description="The same command as `photonhub upgrade`, named for a "
                    "first install: ask the PhotonHub service which client and "
                    "solver this account should run, then download, check and "
                    "install the solver, moving the client with pip when it is "
                    "older. On a computer that has a solver it upgrades it; "
                    "nothing moves to an older version.")

    license_parser = subcommands.add_parser("license", help="manage the local solver's offline license")
    actions = license_parser.add_subparsers(dest="license_action", required=True)
    for name in ("activate", "renew", "status", "deactivate"):
        action = actions.add_parser(name)
        if name != "status":
            action.add_argument("--service", help="PhotonHub licensing service HTTPS origin; defaults to "
                                                  "the last one used, then the production service")
            action.add_argument("--remember", action="store_true", help="save credential in the operating-system keyring for automatic renewal")
        action.set_defaults(func=_license)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
