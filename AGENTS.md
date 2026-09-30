# Coding instructions

## General
- Write clear, readable, maintainable code.
- All code must be documented.
- All analyses must be fully reproducible.
- Prefer simple implementations over unnecessary complexity.
- Do not introduce new dependencies unless necessary.

## Documentation
- Add docstrings to functions describing their purpose, inputs, and outputs.
- Comment non-obvious implementation decisions.
- Update relevant documentation when behaviour changes.
- Make in-line comments where explicit explanation is warranted

## Reproducibility
- Never hard-code machine-specific absolute paths.
- Set or expose random seeds whenever randomness is used.
- Keep analysis parameters explicit rather than hidden in code.
- Record/package dependencies where appropriate.
- Code should run from a clean checkout of the repository.

## Making changes
- Preserve existing project conventions unless there is a good reason to change them.
- Make the smallest change necessary to accomplish the task.
- Do not silently change unrelated functionality.
- Run relevant tests/checks after making changes.