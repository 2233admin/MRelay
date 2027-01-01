<!-- whole -->
Model the head of an anime character from drawings, in plain clay. Nobody is there to ask; work on your own until it is done.

The drawings show only the shell of the face: forehead to chin, with ears, eyeballs and brows, open at the top and at the back. Make just that, with its edge where it is drawn: no skull, no neck, no hair, no colour.

It has to be good in two ways. Its shape and its place in space are those of the drawings, from every side, also from those that are not drawn. And it is wired to be animated: quads, closed loops round the eyes and the mouth, a few hundred to about 3000 faces before any smoothing.
<!-- repair -->
`start.blend` holds the head of an anime character, the object `Head`. It is almost right: one thing about it is wrong, and nobody has said what. Find it by comparing the head with the drawings and looking at its wires, and mend it. Nobody is there to ask; work on your own until it is done.

Leave everything else exactly as it is: what was good and is changed counts against you twice. Do not build the head anew, do not smooth it, add no modifiers. If you find a second thing you would do otherwise, leave it.
<!-- both -->

You are in the folder of this job; work only here, look nowhere else on this computer, download nothing.

- `drawings/`: `front.png`, `left.png`, `back.png`, `front45.png`, and `camera.json` with the numbers of the camera: parallel projection, so every pixel is a place in metres. z is up, the face looks to -y.
- Blender 5.3 as a Python module: `bash py.sh your_script.py` (`import bpy`), one at a time.
<!-- given -->

Hand in `head.blend` in this folder: a scene with nothing but the head in it, in metres, in the place the drawings give it. Write what you did and what still differs into `NOTES.md`, in a few lines.
