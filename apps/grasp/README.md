# Grasp

Open a robot or any 3D model in the browser and look at it with your bare hands. A laptop camera is enough. Everything also works with a mouse, a trackpad or the keyboard.

## Run it

You need [Node.js](https://nodejs.org) 22.12 or newer. In PowerShell or any terminal:

```sh
cd apps/grasp
npm install
npm run dev
```

Your browser opens the app. Press **Use my hands** and allow the camera. The picture is read on your computer and never sent anywhere.

## With your hands

| Do this | It does this |
|---|---|
| Point, fingers relaxed | Highlights a part or a button |
| Pinch quickly | Clicks it |
| Pinch twice on a part | Zooms to it |
| Pinch and drag | Turns the model, or moves it, or bends a joint, whichever tool is chosen at the bottom |
| Pinch with both hands and pull apart | Zooms |
| Hold two flat palms up, then pull apart | Explodes the model |
| Make a fist, or lower your hand | Nothing. Use it to rest or start again from a comfortable spot |

Rest your elbow on the desk. Small movements cover the whole screen, and the sensitivity slider under the camera picture changes how small.

## With a mouse

Drag turns, right-drag moves, the wheel zooms, a click selects and a double click zooms to a part.

Keys: `T` turn, `M` move, `G` pose, `D` measure, `E` explode, `F` zoom to the selection, `R` reset, `P` parts, `J` joints, `/` find a part, `I` isolate, `H` hide, `C` collision shapes, `1` to `7` views, `\` hide the controls, `Esc` step back.

## What it opens

- Robots: URDF, xacro, SRDF (with its URDF), SDF and MuJoCo XML.
- Meshes: STL, OBJ, DAE, glTF, PLY, 3MF, FBX and USD, alone or as part of a robot.

Drop the robot's whole folder or a zip, so that its meshes come along. STEP and other CAD files need exporting to one of these first.

## Work on it

`npm test` runs the tests and `npm run build` makes a static site in `dist/`. The design and the research behind it are in [the spec](../../docs/superpowers/specs/2026-12-27-grasp-design.md).

```
samples       three models to start with, packed by tools/sample-packs.ts
src/files     what the user opened, looked up the way robot formats refer to it
src/formats   every format becomes one RobotModel
src/scene     drawing with three.js. viewer.ts is the only door in
src/input     mouse, keyboard and hands. All of them call the same viewer methods
src/ui        panels and controls
```

MediaPipe stays at 0.10.35 because later versions send usage statistics to Google.

The sample robots and the hand networks have their own licences. See `samples/NOTICE.md` and `src/input/hands/network/NOTICE.txt`.
