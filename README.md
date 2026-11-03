# CloudSat monocular pose estimation

Estimates CloudSat's pose relative to a chaser camera from single images. See `CLAUDE.md`
for the pipeline and conventions.

## Limitations

- Space-only backgrounds; Earth in the frame is not covered.
- Label accuracy: the projected mesh bounds match the rendered silhouette to a median of 0.52 px,
  with a maximum of 3.7 px in train and 2.4 px in val, measured at an alpha cutoff of 0.5. The tail
  is an alpha-cutoff effect, where thin geometry fades below the cutoff, not a label error:
  re-rendering the val poses at a cutoff of 0.02 lowers the val maximum to 1.95 px. Train was not
  re-rendered, so its 3.7 px is presumed to be the same effect.
- The tumble sequence's inertia [I] is approximate: principal moments of about 544, 610 and
  775 kg m^2, built from boxes for an assumed total mass of about 850 kg, taken about the B origin
  as if it were the centre of mass. It is not flight data, so the sequence is a plausible tumble,
  not CloudSat's real dynamics.
