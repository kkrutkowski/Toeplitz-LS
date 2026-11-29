"""PEP 517 backend used inside the sdist to compile the library at install time.

``dispatch.sdist`` copies this file verbatim into the archive as
``tls_source_build.py``, so it must stay standalone: no imports from the
``dispatch`` package and no third-party dependencies.  It is checked and
formatted with the rest of the tree, but only this file's own module-level code
runs inside the archive.

The wheels are the fast path: they carry one library per microarchitecture
variant and pick one at import.  This backend is the fallback for platforms
without a wheel, and it produces the layout the runtime already understands --
a single ``toeplitz_ls/tls.so``, the "source build" that ``_dispatch.load()``
loads when no manifest is present.

The compile mirrors the ``generic`` target of the repository Makefile, minus
``-march=native``: the result has to run on every machine of the platform, not
just on the one that built it.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = "toeplitz_ls"

# Every translation unit of the library, once per precision (Makefile: LIB_SOURCES).
SCALAR_SOURCES = ("nanofft", "nufft1", "linalg", "chi2per", "utils")
PRECISIONS = (
    ("tlsf", None, ()),
    ("tls", "DOUBLE", ()),
    ("tlsdd", "DOUBLE_DOUBLE", ("-fno-fast-math",)),
    ("tlsh", "HALF", ()),
)
# Compiled once each: they are precision independent.
SHARED_SOURCES = ("tuning", "cpu_features", "probe_arm64")

CFLAGS = (
    "-std=gnu11",
    "-O3",
    "-ffast-math",
    "-Wall",
    "-Wextra",
    "-fPIC",
    "-fvisibility=hidden",
    "-DTLS_BUILD_SHARED",
    "-DMAX_TWIDDLE_REUSE=16",
)


class BuildError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------
def _cc() -> str:
    return os.environ.get("CC") or "cc"


def _run(cmd) -> None:
    result = subprocess.run([str(part) for part in cmd], text=True, capture_output=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise BuildError("command failed: %s" % " ".join(str(part) for part in cmd))


def _run_parallel(cmds) -> None:
    if len(cmds) <= 1:
        for cmd in cmds:
            _run(cmd)
        return
    workers = min(len(cmds), os.cpu_count() or 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_run, cmd) for cmd in cmds]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise


def compile_library(build_dir: Path) -> Path:
    """Compile and link the baseline library; return the shared object."""
    include = HERE / "include"
    generated = build_dir / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    # chi2per.c includes "scaling.h"; the Makefile stages scaling_generic.h the
    # same way so that a native build can substitute a measured one.
    shutil.copyfile(include / "scaling_generic.h", generated / "scaling.h")

    flags = [*CFLAGS, "-I" + str(include), "-I" + str(generated)]
    objects = []
    compile_cmds = []
    cc = _cc()
    for name, define, extra in PRECISIONS:
        for source in SCALAR_SOURCES:
            if source == "utils" and define == "HALF":
                continue
            obj = build_dir / ("%s_%s.o" % (name, source))
            cmd = [cc, *flags, *extra]
            if define:
                cmd.append("-D" + define)
            cmd += ["-c", str(HERE / "src" / (source + ".c")), "-o", str(obj)]
            compile_cmds.append(cmd)
            objects.append(obj)
    for source in SHARED_SOURCES:
        obj = build_dir / (source + ".o")
        compile_cmds.append([cc, *flags, "-c", str(HERE / "src" / (source + ".c")), "-o", str(obj)])
        objects.append(obj)
    _run_parallel(compile_cmds)

    library = build_dir / "tls.so"
    link = [cc, *flags, "-shared", "-o", str(library), *objects, "-lm"]
    if platform.system() == "Darwin":
        link += ["-Wl,-install_name,@loader_path/" + library.name, "-Wl,-S", "-Wl,-x"]
    _run(link)
    if platform.system() == "Linux":
        strip = shutil.which("llvm-strip") or shutil.which("strip")
        if strip:
            subprocess.run([strip, "-s", str(library)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return library


VULKAN_SOURCES = (
    "common/vk_loader.c",
    "common/vk_device.c",
    "common/vk_context.c",
    "bitrev/vk_bitrev.c",
    "fft/vk_dif.c",
    "nufft/vk_nufft1.c",
    "periodogram/vk_subgrid.c",
    "linalg/vk_levinson.c",
    "periodogram/vk_engine.c",
    "impl.c",
)


def _vulkan_requested(config_settings=None) -> bool:
    env_flag = os.environ.get("TOEPLITZ_LS_BUILD_VULKAN", "").strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True
    if isinstance(config_settings, dict):
        val = str(config_settings.get("vulkan", "")).strip().lower()
        if val in ("1", "true", "yes", "on"):
            return True
    return False


def _vulkan_include_dir() -> Path:
    candidates = []
    sdk = os.environ.get("VULKAN_SDK", "").strip()
    if sdk:
        candidates.append(Path(sdk) / "include")
    candidates.extend([Path("/usr/local/VulkanSDK/default/include"), Path("/usr/include"), Path("/usr/local/include")])
    for path in candidates:
        if (path / "vulkan" / "vulkan.h").is_file():
            return path
    raise BuildError("vulkan/vulkan.h not found (install Vulkan headers or set VULKAN_SDK)")


def compile_vulkan_library(build_dir: Path) -> Path:
    """Generate shaders + PSWF tables and compile ``tls_vulkan.so`` (opt-in C23 build)."""
    vk_dir = HERE / "offload" / "vulkan"
    gen_dir = build_dir / "vulkan-gen"
    obj_dir = build_dir / "vulkan-obj"
    gen_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    _run([sys.executable, str(vk_dir / "codegen" / "pswf_tables.py")])
    _run([sys.executable, str(vk_dir / "codegen" / "compile_shaders.py"), "--out-dir", str(gen_dir)])

    vk_inc = _vulkan_include_dir()
    base_flags = [
        "-std=c23",
        "-Wall",
        "-Wextra",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-ffp-contract=fast",
        "-fPIC",
        "-fvisibility=hidden",
        "-ffunction-sections",
        "-fdata-sections",
        "-DVK_NO_PROTOTYPES",
        "-I" + str(vk_dir),
        "-I" + str(gen_dir),
        "-I" + str(vk_inc),
    ]
    if platform.system() == "Linux":
        base_flags.append("-D_GNU_SOURCE")

    objects = []
    compile_cmds = []
    cc = _cc()
    for rel in VULKAN_SOURCES:
        obj = obj_dir / (rel.replace("/", "_") + ".o")
        compile_cmds.append([cc, "-O3", *base_flags, "-c", str(vk_dir / rel), "-o", str(obj)])
        objects.append(obj)
    spv_obj = obj_dir / "shaders_spv.o"
    compile_cmds.append([cc, "-Os", "-fno-asynchronous-unwind-tables", *base_flags, "-c", str(gen_dir / "shaders_spv.c"), "-o", str(spv_obj)])
    objects.append(spv_obj)
    _run_parallel(compile_cmds)

    library = build_dir / "tls_vulkan.so"
    link = [_cc(), "-shared", "-o", str(library), *objects]
    if platform.system() == "Darwin":
        link += ["-Wl,-install_name,@loader_path/tls_vulkan.so", "-Wl,-S", "-Wl,-x"]
    else:
        link += [
            "-Wl,--version-script=" + str(vk_dir / "tls_vulkan.map"),
            "-Wl,--gc-sections",
            "-Wl,-O1",
            "-Wl,--as-needed",
            "-ldl",
            "-lm",
            "-lpthread",
        ]
    _run(link)
    if platform.system() == "Linux":
        strip = shutil.which("llvm-strip") or shutil.which("strip")
        if strip:
            subprocess.run([strip, "-s", str(library)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return library


# ---------------------------------------------------------------------------
# Wheel metadata
# ---------------------------------------------------------------------------
def _pkg_info() -> str:
    return (HERE / "PKG-INFO").read_text(encoding="utf-8")


def _version() -> str:
    for line in _pkg_info().splitlines():
        if line.startswith("Version: "):
            return line[len("Version: ") :].strip()
        if not line.strip():
            break
    raise BuildError("PKG-INFO has no Version field")


def platform_tag() -> str:
    """The wheel tag of the platform this build runs on."""
    system = platform.system()
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "arm64" if system == "Darwin" else "aarch64"}.get(machine, machine)

    if system == "Linux":
        return "linux_%s" % machine
    if system == "Darwin":
        release = platform.mac_ver()[0] or "11.0"
        parts = [int(part) for part in release.split(".")[:2]]
        while len(parts) < 2:
            parts.append(0)
        return "macosx_%d_%d_%s" % (parts[0], parts[1], machine)
    raise BuildError(
        "this source distribution only builds on Linux and macOS (%s/%s here); install a prebuilt wheel for your platform instead" % (system, machine)
    )


def _dist_info() -> str:
    return "%s-%s.dist-info" % (PACKAGE, _version())


def _wheel_file() -> str:
    return "%s-%s-py3-none-%s.whl" % (PACKAGE, _version(), platform_tag())


def _record(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
    return "%s,sha256=%s,%d" % (name, digest, len(data))


# ---------------------------------------------------------------------------
# PEP 517 hooks
# ---------------------------------------------------------------------------
def get_requires_for_build_wheel(config_settings=None):
    return []


def get_requires_for_build_sdist(config_settings=None):
    return []


def prepare_metadata_for_build_wheel(metadata_directory, config_settings=None):
    dist_info = Path(metadata_directory) / _dist_info()
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(_pkg_info(), encoding="utf-8")
    (dist_info / "WHEEL").write_text(_wheel_metadata(), encoding="utf-8")
    return dist_info.name


def _wheel_metadata() -> str:
    return "\n".join(
        [
            "Wheel-Version: 1.0",
            "Generator: toeplitz-ls source backend",
            "Root-Is-Purelib: false",
            "Tag: py3-none-%s" % platform_tag(),
            "",
        ]
    )


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    build_dir = HERE / ".tls-build"
    library = compile_library(build_dir)
    vk_library = compile_vulkan_library(build_dir) if _vulkan_requested(config_settings) else None

    dist_info = _dist_info()
    out = Path(wheel_directory) / _wheel_file()
    record: list[str] = []
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as wheel:

        def add(name: str, data: bytes) -> None:
            wheel.writestr(name, data)
            record.append(_record(name, data))

        for source in sorted((HERE / PACKAGE).rglob("*.py")):
            rel = source.relative_to(HERE / PACKAGE).as_posix()
            add("%s/%s" % (PACKAGE, rel), source.read_bytes())
        add("%s/tls.so" % PACKAGE, library.read_bytes())
        if vk_library is not None:
            add("%s/offload/vulkan/_lib/tls_vulkan.so" % PACKAGE, vk_library.read_bytes())
        add("%s/METADATA" % dist_info, _pkg_info().encode("utf-8"))
        add("%s/WHEEL" % dist_info, _wheel_metadata().encode("utf-8"))
        add("%s/licenses/LICENSE" % dist_info, (HERE / "LICENSE").read_bytes())
        record.append("%s/RECORD,," % dist_info)
        wheel.writestr("%s/RECORD" % dist_info, "\n".join(record) + "\n")

    return out.name


def build_sdist(sdist_directory, config_settings=None):
    name = "%s-%s.tar.gz" % (PACKAGE, _version())
    out = Path(sdist_directory) / name
    with tarfile.open(out, "w:gz") as archive:
        for item in sorted(HERE.rglob("*")):
            relative = item.relative_to(HERE)
            if ".tls-build" in relative.parts or item.suffix in (".pyc", ".o", ".so", ".whl"):
                continue
            archive.add(item, arcname="%s-%s/%s" % (PACKAGE, _version(), relative), recursive=False)
    return name


if __name__ == "__main__":
    # Usable by hand after unpacking the sdist:
    #   python tls_source_build.py                # CPU library only (default)
    #   python tls_source_build.py --with-vulkan  # CPU + Vulkan offload library
    import argparse

    parser = argparse.ArgumentParser(description="Compile Toeplitz-LS from source distribution.")
    parser.add_argument(
        "--with-vulkan", action="store_true", help="also generate shaders and compile tls_vulkan.so (requires C23 + glslc + spirv-tools + Vulkan headers)"
    )
    args = parser.parse_args()
    print("compiling %s for %s" % (PACKAGE, platform_tag()))
    print(compile_library(HERE / ".tls-build"))
    if args.with_vulkan:
        print(compile_vulkan_library(HERE / ".tls-build"))
