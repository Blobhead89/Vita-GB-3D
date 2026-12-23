#!/usr/bin/env python3
"""Assemble a Vita VPK from the preserved eboot and local LiveArea assets."""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parent
BACKUP_EBOOT = ROOT / "eboot_full_backup.bin"
OUTPUT_VPK = ROOT / "vita_gb_release.vpk"
LIVEAREA = ROOT / "sce_sys" / "livearea" / "contents"
EXPECTED_FILES = (
    "eboot.bin",
    "sce_sys/param.sfo",
    "sce_sys/icon0.png",
    "sce_sys/livearea/contents/bg.png",
    "sce_sys/livearea/contents/startup.png",
    "sce_sys/livearea/contents/template.xml",
)


def require_backup() -> None:
    if not BACKUP_EBOOT.is_file():
        raise FileNotFoundError(f"Required backup binary is missing: {BACKUP_EBOOT}")
    print(f"Found {BACKUP_EBOOT.name}: {BACKUP_EBOOT.stat().st_size:,} bytes")


def find_raw_image(prefix: str) -> Path:
    matches = [
        path
        for path in ROOT.glob(f"{prefix}_raw.*")
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
    ]
    if not matches:
        raise FileNotFoundError(
            f"Missing {prefix}_raw.jpg or {prefix}_raw.jpeg in {ROOT}"
        )
    if len(matches) != 1:
        names = ", ".join(path.name for path in matches)
        raise RuntimeError(f"Expected one {prefix} raw JPEG, found: {names}")
    return matches[0]


def load_pillow():
    try:
        from PIL import Image
    except ImportError:
        print("Pillow is missing; attempting installation with pip...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--user", "Pillow"],
            check=True,
        )
        from PIL import Image
    return Image


def find_param_sfo() -> bytes:
    candidates = (
        ROOT / "vita_gb.vpk",
        ROOT / "build" / "vita_gb.vpk",
        Path(
            "/mnt/c/Users/asabi/AppData/Roaming/Vita3K/Vita3K/"
            "ux0/app/VTGB00001/sce_sys/param.sfo"
        ),
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        if candidate.suffix.lower() == ".vpk":
            try:
                with zipfile.ZipFile(candidate) as archive:
                    return archive.read("sce_sys/param.sfo")
            except (KeyError, zipfile.BadZipFile) as exc:
                print(f"Could not read param.sfo from {candidate}: {exc}")
                continue
        return candidate.read_bytes()
    raise FileNotFoundError("Could not find param.sfo in an existing VPK or Vita3K")


def convert_image(Image, source: Path, destination: Path, size, mode=None) -> None:
    with Image.open(source) as image:
        image.load()
        converted = image.convert(mode) if mode else image.copy()
        converted = converted.resize(size, Image.Resampling.LANCZOS)
        converted.save(destination, format="PNG")


def main() -> int:
    require_backup()
    LIVEAREA.mkdir(parents=True, exist_ok=True)
    (ROOT / "sce_sys").mkdir(parents=True, exist_ok=True)

    raw_icon = find_raw_image("icon0")
    raw_background = find_raw_image("bg")
    raw_startup = find_raw_image("startup")
    Image = load_pillow()
    param_sfo = find_param_sfo()

    convert_image(Image, raw_icon, ROOT / "sce_sys" / "icon0.png", (128, 128), "RGBA")
    convert_image(
        Image,
        raw_background,
        LIVEAREA / "bg.png",
        (840, 500),
        "RGB",
    )
    convert_image(
        Image,
        raw_startup,
        LIVEAREA / "startup.png",
        (280, 158),
        "RGBA",
    )

    template = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<livearea style="a1">\n'
        "  <livearea_background>\n"
        "    <image>bg.png</image>\n"
        "  </livearea_background>\n"
        "  <gate>\n"
        "    <startup_image>startup.png</startup_image>\n"
        "  </gate>\n"
        "</livearea>\n"
    )
    template_path = LIVEAREA / "template.xml"
    template_path.write_text(template, encoding="utf-8")
    ElementTree.parse(template_path)
    (ROOT / "sce_sys" / "param.sfo").write_bytes(param_sfo)

    staged = {
        "eboot.bin": BACKUP_EBOOT,
        "sce_sys/param.sfo": ROOT / "sce_sys" / "param.sfo",
        "sce_sys/icon0.png": ROOT / "sce_sys" / "icon0.png",
        "sce_sys/livearea/contents/bg.png": LIVEAREA / "bg.png",
        "sce_sys/livearea/contents/startup.png": LIVEAREA / "startup.png",
        "sce_sys/livearea/contents/template.xml": template_path,
    }
    temporary_vpk = ROOT / ".vita_gb_release.vpk.tmp"
    try:
        with zipfile.ZipFile(temporary_vpk, "w") as archive:
            for archive_name, source in staged.items():
                compression = (
                    zipfile.ZIP_STORED
                    if archive_name == "eboot.bin"
                    else zipfile.ZIP_DEFLATED
                )
                archive.write(source, archive_name, compress_type=compression)
        os.replace(temporary_vpk, OUTPUT_VPK)
    finally:
        if temporary_vpk.exists():
            temporary_vpk.unlink()

    with zipfile.ZipFile(OUTPUT_VPK) as archive:
        actual_files = set(archive.namelist())
        if actual_files != set(EXPECTED_FILES):
            raise RuntimeError(f"Unexpected VPK file list: {sorted(actual_files)}")
        if archive.read("eboot.bin") != BACKUP_EBOOT.read_bytes():
            raise RuntimeError("Packaged eboot.bin differs from the backup binary")
        print(f"\nCreated {OUTPUT_VPK}:")
        for info in archive.infolist():
            print(f"  {info.filename}\t{info.file_size:,} bytes")

    with Image.open(LIVEAREA / "bg.png") as image:
        if image.size != (840, 500) or image.mode != "RGB":
            raise RuntimeError("bg.png must be 840x500 RGB with no alpha channel")
    with Image.open(LIVEAREA / "startup.png") as image:
        if image.size != (280, 158):
            raise RuntimeError("startup.png must be exactly 280x158")
    with Image.open(ROOT / "sce_sys" / "icon0.png") as image:
        if image.size != (128, 128):
            raise RuntimeError("icon0.png must be exactly 128x128")
    print("\nVerified image dimensions, background RGB mode, XML, and eboot bytes.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Release packaging failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
