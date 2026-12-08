# party3d

A 3D party room in one HTML file. It has an LED dance floor, a mirror ball that throws light dots on the walls, sweeping spotlights, a DJ booth, and a crowd of bean-shaped dancers in party hats. Everything moves to a house beat that the browser synthesizes live with the Web Audio API, so there are no audio files.

## Run it

Open `index.html` in a browser. To serve it locally instead:

```bash
python3 -m http.server 8000
```

Then visit http://localhost:8000. The page loads three.js (0.170.0) from jsDelivr, so it needs a network connection the first time.

## Controls

| Action | Mouse / touch | Key |
| --- | --- | --- |
| Start or pause the music | **Start the music** | `Space` |
| Change tempo (100–140 BPM) | Tempo slider | |
| Change the colour vibe | Disco, Sunset, Lagoon, Candy | `1`–`4` |
| Invite another dancer (up to 24) | **+ Dancer** | `G` |
| Confetti | **Confetti** | `C` |
| Build-up and drop | **The drop** | `D` |
| Look around | Drag, scroll to zoom | |
| Change a dancer's move | Tap the dancer | |

**The drop** waits for the next bar. Then it plays a two-bar build-up: a snare roll, a noise riser, and a filter sweep while the spotlights close in. On the drop, confetti fires, everyone jumps, and the floor flashes on the beat for eight bars.

Floor flashes stay at the beat rate, at most 140 BPM (about 2.3 flashes a second), which is under the common 3 Hz photosensitivity guideline. With `prefers-reduced-motion` set, the camera stops auto-orbiting and shaking and the floor glows more softly.

The page remembers your tempo and vibe in `localStorage`.
