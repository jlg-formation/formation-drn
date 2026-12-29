#!/usr/bin/env python3
"""Diagnostic de l'environnement de la formation DRN (`mise run doctor`).

Vérifie les outils (mise, git, uv, bun), les variables de proxy et de
certificats, l'accès réseau réel (dont le téléchargement d'un fichier),
l'environnement Python du projet (PyTorch, CUDA) et l'espace disque.

Niveaux : OK (tout fonctionne), WARNING (non bloquant), ERROR (bloquant).
Le script n'utilise que la bibliothèque standard : il tourne avec
`uv run --no-project`, même si le projet n'est pas encore installé.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OK, WARNING, ERROR = "OK", "WARNING", "ERROR"
ICONS = {OK: "✅", WARNING: "⚠️ ", ERROR: "❌"}
MIN_FREE_GB = 20
CRITICAL_FREE_GB = 5

ENDPOINTS = [
    ("GitHub", "https://github.com/"),
    ("PyPI", "https://pypi.org/simple/pip/"),
    ("Index PyTorch", "https://download.pytorch.org/whl/cu126/"),
    ("Registre npm", "https://registry.npmjs.org/react/latest"),
]
RAW_FILE_URL = "https://raw.githubusercontent.com/github/gitignore/main/Python.gitignore"
PROXY_VARS = ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"]
CA_VARS = ["SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS"]
INDEX_VARS = ["UV_INDEX_URL", "UV_DEFAULT_INDEX", "PIP_INDEX_URL", "NPM_CONFIG_REGISTRY", "BUN_CONFIG_REGISTRY"]
PACKAGES = ["torch", "torchvision", "numpy", "onnx", "matplotlib", "ipykernel"]

PROBE = """
import importlib, json
info = {}
for name in %r:
    try:
        info[name] = getattr(importlib.import_module(name), "__version__", "?")
    except Exception as exc:
        info[name] = f"ERR {type(exc).__name__}: {exc}"
try:
    import torch
    info["cuda"] = torch.cuda.is_available()
    info["gpu"] = torch.cuda.get_device_name(0) if info["cuda"] else None
except Exception:
    info["cuda"], info["gpu"] = False, None
print(json.dumps(info))
""" % PACKAGES

levels: list[str] = []


def report(level: str, label: str, detail: str = "", hint: str | None = None) -> None:
    levels.append(level)
    print(f"{ICONS[level]} {label:<26} {detail}".rstrip())
    if hint and level != OK:
        print(f"   ↳ {hint}")


def section(title: str) -> None:
    print(f"\n── {title} ──")


def run(cmd: list[str], timeout: float = 30, stdin: str | None = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            input=stdin.encode("utf-8") if stdin is not None else None,
            capture_output=True,
            timeout=timeout,
            cwd=ROOT,
        )
    except subprocess.TimeoutExpired:
        return 1, "délai dépassé"
    except OSError as exc:
        return 1, str(exc)
    return proc.returncode, (proc.stdout + proc.stderr).decode("utf-8", errors="replace").strip()


def mask(url: str) -> str:
    """Masque les identifiants éventuels d'une URL de proxy."""
    return re.sub(r"(://)[^/@]+@", r"\1***@", url)


def fetch(url: str, limit: int | None = None, timeout: float = 15) -> tuple[bytes, float]:
    request = urllib.request.Request(url, headers={"User-Agent": "formation-drn-doctor"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read(limit) if limit else response.read()
    return body, (time.perf_counter() - start) * 1000


def fetch_retry(url: str, limit: int | None = None, attempts: int = 3) -> tuple[bytes, float]:
    """Réessaie les erreurs de connexion transitoires, pas les réponses HTTP."""
    for attempt in range(1, attempts + 1):
        try:
            return fetch(url, limit)
        except urllib.error.HTTPError:
            raise
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(1)
    raise AssertionError("unreachable")


def route(url: str) -> str:
    """Indique si l'URL passe par un proxy ou une connexion directe."""
    parts = urllib.parse.urlsplit(url)
    if urllib.request.proxy_bypass(parts.hostname or ""):
        return " — direct"
    proxy = urllib.request.getproxies().get(parts.scheme)
    return f" — via proxy {mask(proxy)}" if proxy else " — direct"


def explain(exc: Exception) -> tuple[str, str]:
    """Traduit une erreur réseau en diagnostic et en piste de solution.

    Les conseils liés au proxy ne sont donnés que si un proxy est configuré.
    """
    proxied = bool(urllib.request.getproxies())
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 407:
            return "proxy : authentification requise (407)", "Renseignez user:motdepasse dans HTTPS_PROXY (http://user:pass@proxy:port)."
        if exc.code in (401, 403):
            return f"accès refusé (HTTP {exc.code})", "Accès bloqué par le réseau ou le pare-feu : demandez à la DSI de l'autoriser."
        return f"erreur HTTP {exc.code}", "Le serveur a répondu mais avec une erreur ; réessayez plus tard."
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    if isinstance(reason, ssl.SSLError):
        if proxied:
            hint = "Le proxy intercepte le HTTPS : exportez le certificat racine de la DSI et définissez SSL_CERT_FILE, NODE_EXTRA_CA_CERTS, puis UV_NATIVE_TLS=1."
        else:
            hint = "Un antivirus ou un filtre HTTPS intercepte la connexion : désactivez l'inspection HTTPS ou ajoutez son certificat racine (SSL_CERT_FILE, UV_NATIVE_TLS=1)."
        return "certificat TLS non reconnu", hint
    if isinstance(reason, socket.gaierror):
        hint = "Vérifiez la connexion Internet et la valeur de HTTPS_PROXY." if proxied else "Vérifiez la connexion Internet."
        return "DNS : nom de domaine introuvable", hint
    if isinstance(reason, TimeoutError):
        hint = "Proxy ou pare-feu injoignable : vérifiez HTTPS_PROXY et la connexion." if proxied else "Réseau lent ou bloqué : réessayez, ou vérifiez le pare-feu."
        return "délai dépassé", hint
    if isinstance(reason, ConnectionRefusedError):
        hint = "Vérifiez l'adresse et le port de HTTPS_PROXY / HTTP_PROXY." if proxied else "Connexion refusée par le site : réessayez plus tard."
        return "connexion refusée" + (" : proxy injoignable ?" if proxied else ""), hint
    if isinstance(reason, ConnectionError):
        hint = (
            "Le proxy ou un antivirus interrompt la connexion HTTPS : vérifiez HTTPS_PROXY, et signalez-le à la DSI si le site doit être accessible."
            if proxied
            else "Connexion interrompue (antivirus, pare-feu ou site instable) : relancez `mise run doctor`. Si cela persiste, vérifiez l'antivirus ou le pare-feu."
        )
        return "connexion coupée par le réseau", hint
    return f"{type(reason).__name__}: {reason}", "Vérifiez la connexion réseau" + (" et les variables de proxy." if proxied else ".")


def expected_versions() -> dict[str, str]:
    data = tomllib.loads((ROOT / "mise.toml").read_text(encoding="utf-8"))
    return {name: str(version) for name, version in data.get("tools", {}).items()}


def check_system() -> None:
    section("Système")
    report(OK, "Plateforme", f"{platform.system()} {platform.release()} ({platform.machine()})")
    report(OK, "Python (doctor)", platform.python_version())
    report(OK, "Processeurs", str(os.cpu_count()))
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    detail = f"{free_gb:.0f} Go libres"
    if free_gb < CRITICAL_FREE_GB:
        report(ERROR, "Espace disque", detail, "PyTorch et les jeux de données demandent plusieurs Go : libérez de la place.")
    elif free_gb < MIN_FREE_GB:
        report(WARNING, "Espace disque", detail, f"Moins de {MIN_FREE_GB} Go : l'installation de PyTorch peut échouer.")
    else:
        report(OK, "Espace disque", detail)


def check_tools() -> None:
    section("Outils")
    expected = expected_versions()
    tools = [
        ("git", "Git", ERROR, "Installez Git (https://git-scm.com)."),
        ("mise", "mise", WARNING, "Installez mise (https://mise.jdx.dev)."),
        ("uv", "uv", ERROR, "Lancez `mise install` à la racine du dépôt."),
        ("bun", "Bun", ERROR, "Lancez `mise install` à la racine du dépôt."),
    ]
    for command, label, missing_level, hint in tools:
        path = shutil.which(command)
        if path is None:
            report(missing_level, label, "introuvable dans le PATH", hint)
            continue
        code, out = run([path, "--version"])
        if code != 0:
            report(ERROR, label, "installé mais ne répond pas", hint)
            continue
        match = re.search(r"\d+\.\d+\.\d+", out)
        version = match.group(0) if match else (out.splitlines()[0] if out else "version inconnue")
        if command in expected and version != expected[command]:
            report(WARNING, label, f"{version} (attendu : {expected[command]})", "Lancez `mise install` pour la version du projet.")
        else:
            report(OK, label, version)


def check_proxy() -> None:
    section("Proxy et certificats")
    for var in PROXY_VARS:
        upper, lower = os.environ.get(var), os.environ.get(var.lower())
        value = upper or lower
        if not value:
            report(OK, var, "non défini")
        elif upper and lower and upper != lower:
            report(WARNING, var, "valeurs différentes en majuscules et minuscules", f"{var}={mask(upper)} et {var.lower()}={mask(lower)} : gardez une seule valeur.")
        elif var != "NO_PROXY" and not re.match(r"^[a-z]+://", value, re.IGNORECASE):
            report(WARNING, var, mask(value), "Il manque le schéma : écrivez http://proxy:port et non proxy:port.")
        else:
            report(OK, var, mask(value))

    system_proxies = urllib.request.getproxies()
    if system_proxies:
        report(OK, "Proxy détecté", ", ".join(f"{k}={mask(v)}" for k, v in system_proxies.items()))
    else:
        report(OK, "Proxy détecté", "aucun (connexion directe)")

    for var in CA_VARS:
        value = os.environ.get(var)
        if not value:
            continue
        if Path(value).is_file():
            report(OK, var, value)
        else:
            report(ERROR, var, "fichier introuvable", f"{var} pointe vers {value} qui n'existe pas.")

    for var in INDEX_VARS:
        value = os.environ.get(var)
        if value:
            report(OK, var, f"personnalisé : {mask(value)}")


def check_network() -> None:
    section("Réseau")
    for label, url in ENDPOINTS:
        try:
            _, ms = fetch_retry(url, limit=4096)
            report(OK, label, f"Accessible ({ms:.0f} ms){route(url)}")
        except Exception as exc:
            detail, hint = explain(exc)
            report(ERROR, label, detail, hint)

    try:
        body, ms = fetch_retry(RAW_FILE_URL)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "Python.gitignore"
            target.write_bytes(body)
            intact = target.read_bytes() == body and b"__pycache__" in body
        if intact:
            report(OK, "Téléchargement de fichier", f"{len(body)} o en {ms:.0f} ms{route(RAW_FILE_URL)}")
        else:
            report(ERROR, "Téléchargement de fichier", "contenu inattendu", "Le proxy a probablement remplacé la réponse (page de blocage ?).")
    except Exception as exc:
        detail, hint = explain(exc)
        report(ERROR, "Téléchargement de fichier", detail, hint)


def check_project() -> None:
    section("Projet")
    if (ROOT / "node_modules").is_dir():
        report(OK, "Dépendances web (bun)", "node_modules présent")
    else:
        report(WARNING, "Dépendances web (bun)", "node_modules absent", "Lancez `bun install` à la racine du dépôt (nécessaire pour les sites web des TP).")

    venv_python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not venv_python.exists():
        report(WARNING, "Environnement Python (.venv)", "absent", "Lancez `uv sync` pour l'installer (sinon il sera créé au premier `uv run`).")
        return

    code, out = run([str(venv_python), "-"], timeout=300, stdin=PROBE)
    try:
        info = json.loads(out.splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        report(ERROR, "Environnement Python (.venv)", "inutilisable", "Relancez `uv sync`. Détail : " + out[-200:].replace("\n", " "))
        return

    for name in PACKAGES:
        version = info.get(name, "")
        if version.startswith("ERR"):
            report(ERROR, name, "import impossible", f"{version[:120]} — relancez `uv sync`.")
        else:
            report(OK, name, f"{version} — import réussi")

    if info.get("cuda"):
        report(OK, "GPU CUDA", info.get("gpu") or "disponible")
    else:
        report(WARNING, "GPU CUDA", "absent — CPU utilisé", "Normal sans GPU NVIDIA : les TP fonctionnent sur CPU, plus lentement.")


def main() -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass

    print("=== DRN Environment Doctor ===")
    check_system()
    check_tools()
    check_proxy()
    check_network()
    check_project()

    counts = {level: levels.count(level) for level in (OK, WARNING, ERROR)}
    print(f"\n{counts[OK]} OK, {counts[WARNING]} avertissement(s), {counts[ERROR]} erreur(s)")
    if counts[ERROR]:
        print("❌ Problèmes bloquants : corrigez les points ci-dessus ou montrez cette sortie à l'animateur.")
        return 1
    if counts[WARNING]:
        print("⚠️  Environnement utilisable, avec des avertissements.")
    else:
        print("✅ Environnement prêt pour les TP !")
    return 0


if __name__ == "__main__":
    sys.exit(main())
