# Motion Transfer Reference & Review Checklist

Adapted from `harrisliu5525/motion-transfer-examples` for choosing clean reference images/videos and reviewing swapped outputs frame by frame.

## 1. Choosing the Source Face Image (`--source`)

- Sharp, unobstructed face with clear eyes, nose, mouth, and eyebrows.
- Front-facing or mild three-quarter angle with even, neutral lighting.
- No sunglasses, masks, heavy motion blur, or hair covering the face.
- Pass multiple `--source` photos of the same person to average identity embeddings across angles.

## 2. Choosing the Target Reference Video (`--target`)

- One dominant subject or clearly separated performers (use `--face-selector reference:<person.jpg>` for multi-person clips).
- Readable lighting and contrast so skin tone and shadows transfer naturally.
- Avoid extreme rapid 180-degree turns or heavy compression artifacts where facial landmarks drop.

## 3. Output Review Checklist

Inspect these critical moments in the swapped video:

1. **Head turns & profiles:** verify facial landmarks stay locked without edge detachment.
2. **Occlusions:** check moments where hair, hands, microphones, or props cross the face (`--occlusion` enabled).
3. **Color & lighting:** verify skin tone and shadow contrast match the scene (`--color-match`, default `0.65`).
4. **Sharpness & texture:** tune `--enhance-blend` (default `0.80`) or switch `--enhancer gfpgan` vs `gpen256`.
5. **Audio sync:** verify original audio remains aligned in the final `.mp4`.
