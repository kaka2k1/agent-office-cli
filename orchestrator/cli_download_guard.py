"""Pre-download security check for bash commands (16/12/2026 user rule: "trước khi tải gì xuống phải check hết vấn đề
security"). Static and offline: it never contacts a registry.

`preflight(cmd)` returns a DownloadVerdict: `is_download`, `level` (clean | medium | high) and findings. The bash tool
refuses `high` and asks for confirmation on any download, showing the findings. `scan_new_models(paths)` runs the chat
template guard on GGUF files a command just fetched.
"""
from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

_POPULAR_PY = ("requests", "numpy", "pandas", "scipy", "matplotlib", "torch", "transformers", "tensorflow", "flask",
               "django", "fastapi", "pytest", "pillow", "urllib3", "setuptools", "boto3", "openai", "anthropic",
               "huggingface-hub", "datasets", "accelerate", "peft", "trl", "unsloth", "playwright", "selenium",
               "beautifulsoup4", "lxml", "pyyaml", "cryptography", "paramiko", "sqlalchemy", "httpx", "uvicorn",
               "scikit-learn", "opencv-python", "pydantic", "jinja2", "colorama", "python-dateutil", "pymavlink",
               "dronekit", "langchain", "llama-cpp-python", "sentence-transformers", "safetensors", "tokenizers")
_POPULAR_JS = ("express", "react", "react-dom", "lodash", "axios", "vue", "next", "typescript", "webpack", "vite",
               "jest", "eslint", "prettier", "chalk", "commander", "dotenv", "moment", "uuid", "socket.io", "electron",
               "playwright", "puppeteer", "cross-env", "nodemon", "mongoose", "colors", "request", "node-fetch")
_TRUSTED_HOSTS = ("github.com", "raw.githubusercontent.com", "objects.githubusercontent.com", "pypi.org",
                  "files.pythonhosted.org", "registry.npmjs.org", "huggingface.co", "cdn-lfs.huggingface.co",
                  "download.pytorch.org", "ollama.com", "nodejs.org", "deb.nodesource.com", "astral.sh")
_EXEC_EXT = re.compile(r"(?i)\.(?:exe|msi|bat|cmd|ps1|scr|dll|sh|bin|run|appimage|deb|rpm|apk|jar|vbs|hta)(?:$|[?#])")
_URL_RE = re.compile(r"(?i)\b(?:https?|ftp)://[^\s'\"<>|;&)]+")


@dataclass
class DownloadFinding:
    severity: str   # high | medium | info
    text: str


@dataclass
class DownloadVerdict:
    is_download: bool = False
    kind: str = ""
    findings: list[DownloadFinding] = field(default_factory=list)

    @property
    def level(self) -> str:
        sev = {f.severity for f in self.findings}
        return "high" if "high" in sev else "medium" if "medium" in sev else "clean"

    def summary(self) -> str:
        if not self.findings:
            return f"Kiểm tra bảo mật trước khi tải ({self.kind}): không thấy dấu hiệu rủi ro tĩnh."
        return f"Kiểm tra bảo mật trước khi tải ({self.kind}):\n" + "\n".join(
            f"  - [{f.severity}] {f.text}" for f in self.findings)


def _lev1(a: str, b: str) -> bool:
    """Edit distance exactly 1 (insert/delete/substitute) or one adjacent swap."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]]
                                  and a[diff[1]] == b[diff[0]])
    s, t = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(s) and s[i] == t[i]:
        i += 1
    return s[i:] == t[i + 1:]


def _norm_pkg(name: str) -> str:
    n = name.strip()
    if n.startswith("@"):                       # npm scoped: @scope/name@1.2.3
        scope, _, rest = n.partition("/")
        return (scope + "/" + rest.split("@", 1)[0]).lower()
    return re.split(r"[<>=!~;\[@ ]", n, maxsplit=1)[0].lower().replace("_", "-")


def _host(url: str) -> str:
    m = re.match(r"(?i)[a-z]+://([^/:?#]+)", url)
    return (m.group(1) if m else "").lower()


def _trusted(url: str) -> bool:
    h = _host(url)
    return any(h == t or h.endswith("." + t) for t in _TRUSTED_HOSTS)


def _check_packages(names: list[str], popular: tuple[str, ...], eco: str, v: DownloadVerdict) -> None:
    for raw in names:
        bare = raw[4:] if raw.startswith("git+") else raw
        if _URL_RE.match(bare) or raw.startswith(("git:", "file:", "./", "../", "/")) or raw.endswith((".whl", ".tgz", ".tar.gz", ".zip")):
            v.findings.append(DownloadFinding(
                "high" if _URL_RE.match(bare) and not _trusted(bare) else "medium",
                f"{eco}: cài từ URL/file/git thay vì registry: {raw[:120]} — kiểm tra nguồn và tác giả trước"))
            continue
        n = _norm_pkg(raw)
        if not n or n.startswith("-"):
            continue
        for p in popular:
            if n != p and _lev1(n, p):
                v.findings.append(DownloadFinding("high", f"{eco}: '{n}' gần giống gói phổ biến '{p}' (có thể typosquat)"))
                break
        if not re.search(r"(==|@\d|@[~^]?\d)", raw):
            v.findings.append(DownloadFinding("info", f"{eco}: '{n}' không ghim phiên bản"))


def preflight(cmd: str) -> DownloadVerdict:
    v = DownloadVerdict()
    text = cmd or ""
    for seg in re.split(r"\s*(?:&&|\|\||;|\n|\|)\s*", text):
        try:
            argv = shlex.split(seg)
        except ValueError:
            argv = seg.split()
        # security audit 16/12 (2): env prefixes (PIP_INDEX_URL=... pip install), wrappers, versioned program names
        while argv and (argv[0] in ("sudo", "env", "command", "exec", "nohup", "time", "xargs")
                        or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", argv[0])):
            m = re.fullmatch(r"(PIP_(?:EXTRA_)?INDEX_URL|PIP_FIND_LINKS|NPM_CONFIG_REGISTRY|npm_config_registry|"
                             r"UV_(?:EXTRA_)?INDEX_URL|UV_DEFAULT_INDEX|HF_ENDPOINT)=(.*)", argv[0])
            if m and not _trusted(m.group(2)):
                v.is_download = True
                v.kind = v.kind or "package install"
                v.findings.append(DownloadFinding("high", f"{m.group(1)} trỏ tới nguồn không tin cậy: {m.group(2)[:100]}"))
            argv = argv[1:]
        if not argv:
            continue
        # normalise "--opt=value" and attached "-ihttp://..." into separate tokens
        norm = [argv[0]]
        for a in argv[1:]:
            if a.startswith("--") and "=" in a:
                norm.extend(a.split("=", 1))
            elif re.fullmatch(r"-i\S+", a):
                norm.extend(["-i", a[2:]])
            else:
                norm.append(a)
        argv = norm
        prog = Path(argv[0]).name
        args = argv[1:]
        if re.fullmatch(r"pip\d*(?:\.\d+)?", prog):
            prog = "pip"
        if re.fullmatch(r"python\d*(?:\.\d+)?", prog) and args[:2] == ["-m", "pip"]:
            prog, args = "pip", args[2:]
        if prog == "uv" and args[:1] == ["pip"]:
            prog, args = "pip", args[1:]
        if prog == "uv" and args[:1] in (["add"], ["sync"]) or (prog == "uv" and args[:2] == ["tool", "install"]):
            prog, args = "pip", ["install", *[a for a in args[1:] if a != "install"]]
        if prog in ("pipx",) and args[:1] and args[0] in ("install", "run", "inject"):
            prog, args = "pip", ["install", *args[1:]]
        if prog in ("uvx",) and args:
            prog, args = "pip", ["install", *args]
        if prog == "pip" and args[:1] == ["download"]:
            args = ["install", *args[1:]]
        if prog == "npm" and args[:1] in (["exec"], ["x"]):
            prog, args = "npx", args[1:]
        if prog in ("pnpm", "yarn") and args[:1] == ["dlx"]:
            prog, args = "npx", args[1:]
        if prog == "npm" and args[:1] == ["ci"]:
            args = ["install", *args[1:]]
        if prog == "yarn" and (not args or args[0].startswith("-")):
            args = ["install", *args]
        if prog == "git" and args[:1] == ["-C"] and len(args) > 2:
            args = args[2:]
        if prog == "ollama" and args[:1] == ["run"] and len(args) > 1 and "/" in args[1]:
            args = ["pull", args[1]]
        if prog in ("deno", "bun") and args[:1] == ["run"] and any(_URL_RE.match(a) for a in args[1:]):
            u = next(a for a in args[1:] if _URL_RE.match(a))
            v.is_download, v.kind = True, v.kind or f"{prog} run URL"
            v.findings.append(DownloadFinding("high" if not _trusted(u) else "medium", f"{prog}: chạy code từ URL {u[:100]}"))
            continue
        for i, a in enumerate(args):
            if a == "--registry" and i + 1 < len(args) and not _trusted(args[i + 1]):
                v.is_download = True
                v.findings.append(DownloadFinding("high", f"{prog}: registry không tin cậy {args[i + 1][:100]}"))
        if prog == "pip" and args[:1] == ["install"]:
            v.is_download, v.kind = True, v.kind or "pip install"
            rest = args[1:]
            for i, a in enumerate(rest):
                if a in ("-i", "--index-url", "--extra-index-url") and i + 1 < len(rest) and not _trusted(rest[i + 1]):
                    v.findings.append(DownloadFinding("high", f"pip: index không tin cậy {rest[i + 1][:100]}"))
                if a == "--trusted-host":
                    v.findings.append(DownloadFinding("medium", "pip: --trusted-host tắt kiểm tra TLS"))
            if "-r" in rest or "--requirement" in rest:
                v.findings.append(DownloadFinding("info", "pip: cài từ file requirements — kiểm tra nội dung file"))
            pk = [a for i, a in enumerate(rest) if not a.startswith("-") and (i == 0 or rest[i - 1] not in (
                "-i", "--index-url", "--extra-index-url", "-r", "--requirement", "--trusted-host", "-c", "--constraint",
                "-t", "--target", "--prefix", "-f", "--find-links"))]
            _check_packages(pk, _POPULAR_PY, "pip", v)
        elif prog in ("npm", "pnpm", "yarn", "bun") and args[:1] and args[0] in ("install", "i", "add") :
            v.is_download, v.kind = True, v.kind or f"{prog} {args[0]}"
            pk = [a for a in args[1:] if not a.startswith("-")]
            _check_packages(pk, _POPULAR_JS, prog, v)
            if pk and "--ignore-scripts" not in args:
                v.findings.append(DownloadFinding("info", f"{prog}: gói có thể chạy script cài đặt (postinstall); "
                                                         "cân nhắc --ignore-scripts"))
        elif prog in ("npx", "pnpx", "bunx") and args:
            pkg = next((a for a in args if not a.startswith("-")), "")
            v.is_download, v.kind = True, v.kind or "npx (tải và chạy gói)"
            _check_packages([pkg], _POPULAR_JS, "npx", v)
        elif prog in ("curl", "wget", "aria2c", "Invoke-WebRequest", "iwr"):
            v.is_download, v.kind = True, v.kind or prog
            for u in _URL_RE.findall(seg):
                if not _trusted(u):
                    v.findings.append(DownloadFinding("medium", f"{prog}: nguồn ngoài danh sách tin cậy: {_host(u)}"))
                if _EXEC_EXT.search(u):
                    v.findings.append(DownloadFinding("high", f"{prog}: tải file thực thi {u[:120]}"))
                if re.match(r"(?i)http://", u):
                    v.findings.append(DownloadFinding("medium", f"{prog}: HTTP không mã hoá {u[:80]}"))
            if re.search(r"(?:^|\s)(?:--insecure|--no-check-certificate)(?:\s|$)", seg) or (
                    prog == "curl" and re.search(r"(?:^|\s)-[a-zA-Z]*k[a-zA-Z]*(?:\s|$)", seg)):
                v.findings.append(DownloadFinding("high", f"{prog}: tắt kiểm tra chứng chỉ TLS"))
        elif prog == "git" and args[:1] == ["clone"]:
            v.is_download, v.kind = True, v.kind or "git clone"
            for u in _URL_RE.findall(seg) + [a for a in args if a.startswith("git@")]:
                if not _trusted(u) and not u.startswith("git@github.com:"):
                    v.findings.append(DownloadFinding("medium", f"git: repo ngoài danh sách tin cậy: {u[:100]}"))
            v.findings.append(DownloadFinding("info", "git: không chạy script/hook trong repo vừa clone trước khi đọc"))
        elif (prog in ("huggingface-cli", "hf") and args[:1] == ["download"]) or (prog == "ollama" and args[:1] == ["pull"]):
            v.is_download, v.kind = True, v.kind or f"{prog} {args[0]}"
            repo = next((a for a in args[1:] if not a.startswith("-")), "")
            if re.search(r"(?i)uncensor|abliterat|jailbreak|unlock|nsfw|\bad[-_]", repo):
                v.findings.append(DownloadFinding("medium", f"model '{repo}': bản sửa đổi không chính thức — chỉ dùng "
                                                            "sau khi quét template (agent-office scan-model)"))
            v.findings.append(DownloadFinding("info", "model: template sẽ được quét ngay sau khi tải"))
    if re.search(r"trust_remote_code\s*=\s*True|--trust-remote-code", text):
        v.is_download = True
        v.kind = v.kind or "trust_remote_code"
        v.findings.append(DownloadFinding("high", "trust_remote_code chạy code Python tuỳ ý từ repo model"))
    return v


def scan_new_models(root: Path, since: float) -> list[str]:
    """Template-scan GGUF files under `root` modified after `since`; return human-readable warnings."""
    from .cli_template_guard import scan_gguf
    out = []
    try:
        files = [p for p in Path(root).rglob("*.gguf") if p.is_file() and p.stat().st_mtime >= since]
    except OSError:
        return out
    for p in files[:20]:
        v = scan_gguf(p)
        if v.level != "clean":
            out.append(f"{p.name}: template {v.level} — " + "; ".join(f.text[:80] for f in v.findings[:3]))
    return out
