# Vita-GB 3D (v1.0)

**Vita-GB 3D** transforms classic Game Boy (`.gb` / `.gbc`) games into tilted, real-time **60 FPS 3D voxel dioramas** on physical PS Vita hardware.

## Features
- **Real-Time 60 FPS 3D Voxel Engine:** Extrudes sprites, dialogue boxes, and terrain into layered 3D dioramas using an 8×8 FNV-1a spatial mesh cache and a static handheld shell VBO.
- **PS Vita Gyroscope Parallax:** Tilt your handheld to look around the 3D scene in real time.
- **10 Color Palettes:** Classic DMG Green, GB Pocket Silver, GB Light Ice Cyan, Warm Amber Sepia, Virtual Boy Crimson, SGB Classic Pastel, SGB Kirby Rose, SGB Zelda Forest, Midnight Synthwave, and Paperwhite E-Ink.
- **2 Backdrop Modes:** Toggle between a sleek **Pure Black Diorama** and a full **3D Handheld** shell.
- **Emulation Features:** 3 Save State slots, automatic battery `.sav` persistence, smooth **Rewind (`Hold L`)**, **3× Fast-Forward (`Hold R`)**, and stereo Game Boy audio.

## Setup & Controls
1. Ensure **`libshacccg.suprx`** is installed on your PS Vita.
2. Download and install **`Vita-GB-3D_v1.0.vpk`** from the **Releases** tab via **VitaShell**.
3. Place your `.gb` or `.gbc` ROM files in `ux0:data/peanutgb/roms/`.

- **Right Stick:** Orbit 3D Camera (`Select + Right Stick` to Zoom)
- **Hold L / Hold R:** Smooth Rewind / 3× Fast-Forward
- **Select + Start:** Open Menu (`LIBRARY` / `VISUALS` / `STATES` / `AUDIO`)

## Credits
- Emulation Core: **Peanut-GB** (`deltabeard`)
- Graphics & UI: **vitaGL** & **imgui-vita** (`Rinnegatamante`)


## Licenses & Credits
This project uses **vitaGL** (LGPL-3.0), **Peanut-GB** (MIT), and **imgui-vita**. See `COPYING.LESSER` and `COPYING` for full license terms.
