<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Contributing

```sh
python3 -m unittest discover -s tests
```

If that passes, send it.

- Sign off your commits (`git commit -s`).
- Small commits, one line each, starting with `feat:` or `fix:`.
- New dataset? Add it to `data/sources.toml` with its licence first.
- No data from models outside the teacher list in `docs/data-policy.md`.
- Don't commit generated data, checkpoints or exports.
- Changed what the app sees? Update `docs/contract.md`.
- If an AI tool helped, add an `Assisted-By:` trailer.
