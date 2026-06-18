# Data

The artifact uses two real **SocioPatterns** face-to-face contact networks from the
KONECT collection:

- `sociopatterns-hypertext` — Hypertext 2009 conference, 113 attendees.
- `sociopatterns-infectious` — Infectious exhibition, 410 visitors.

Each file is `out.sociopatterns-<name>` with one contact per line as
`u v weight timestamp`. They are small and redistributable.

## Where the data lives in this capsule

The `uct` package resolves these files **relative to itself**
(`uct/../data/sociopatterns`), so the canonical copy is bundled inside the code at
**`code/data/sociopatterns/`**. The capsule therefore runs self-contained, with or
without a separately mounted data asset.

If you prefer the Code Ocean **data-asset** workflow, attach the same
`sociopatterns/` folder as a data asset (it mounts at `/data`). `code/run` detects a
`/data/sociopatterns` mount and bridges it into the package-relative location
automatically, so no code change is needed either way.

The synthetic dynamic SBM — the controlled object that carries the calibration claim —
is generated on the fly from fixed seeds and is not stored here.
