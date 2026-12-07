# VR Real Hands

*[Leer en español](README.md)*

**⬇️ [Download the latest version (Windows, .zip)](https://github.com/JoX3-lab/vr-real-hands-public/releases/latest)**

See your real hands and wheel inside VR while sim racing, using your headset's front cameras. Built for headsets with black-and-white tracking cameras — including older Windows Mixed Reality headsets (with the Oasis driver) — and any other headset whose cameras are available in SteamVR.

🎬 **[See it working (clip)](https://kick.com/jox3/clips/clip_01M970MY0M5E143N4V51PCEC7C)**

**Status:** v2.0, the best version so far. Still in development: it may have bugs.

The app is available in **English and Spanish** (it follows your Windows language; you can change it in *Advanced > Idioma / Language*, applied on restart).

## What it does

- Shows the headset camera image as a SteamVR overlay, fixed in the cockpit.
- Two modes:
  - **Camera with crop:** the image inside an area you choose (ellipse, rectangle or drawn by hand).
  - **Cameras and wheel:** only your hands and the wheel, detected automatically.
- Wheel calibration by resting the headset on the rim (3 points).
- **Hide what gets in the way (camera with crop):** hides what is seen above the rim and the upper hole inside the rim (it turns with the wheel), so you can see the game dashboard. Your hands stay visible (hand detector). No background measuring or learning: about 3-4 ms per frame.
- Optional custom 3D model of your wheel (`.glb`).

## Requirements

- Windows 10 or 11 (64-bit).
- SteamVR with the headset camera enabled (SteamVR > Settings > Camera).
- A Direct3D 11 graphics card.
- No other program using the cameras at the same time (for example, close Rectus first).

## How to use

1. Start SteamVR with the headset connected.
2. Run `VRRealHands.exe` (or `ABRIR_VR_REAL_HANDS.bat` from source). A control window opens on your monitor.
3. Put the headset on, look at the wheel and press **SET IMAGE HERE** (or assign a wheel button — ideally the same one that recenters the view in your game).
4. Start your sim.

Everything is logged to `diagnostico.txt` in the same folder; it helps to troubleshoot problems.

## Important warnings

- **Safety:** if the graphics card hangs, a direct-drive wheel base can get stuck with force applied. During your first tests, keep the base off or your hands off the wheel.
- **Overclock:** an unstable GPU overclock can freeze the headset image while the cameras are in use. If that happens, remove the overclock.
- This is an alpha. It does not modify your game, SteamVR or your wheel: it only reads the cameras and the buttons.

## Files it creates in its folder

`ajustes.json` (settings), `diagnostico.txt` (log), `calibracion_estereo.json` (camera calibration). Delete them to start from scratch.

## Development

Python 3.11 with `numpy<2`, `mediapipe==0.10.14`, `opencv-contrib-python`, `openvr`, `glfw`, `PyOpenGL` (and `pyinstaller` to package with `EMPAQUETAR.bat`). Interface texts live in `idioma.py`.

## Live streams

I test the app live while sim racing. Drop by to see it in action, ask questions or share ideas:

📺 [Twitch](https://www.twitch.tv/jox3) · [YouTube](https://www.youtube.com/channel/UCfFFCDoodHKFVwoSWy1ccnA) · [Kick](https://kick.com/jox3)

## License

© 2026 JoX3-lab. Released under the [PolyForm Noncommercial 1.0.0](LICENSE.md) license: you may use, test and modify it **for noncommercial purposes**. Any commercial use (selling it, including it in a paid product or service, etc.) requires written permission from the author.
