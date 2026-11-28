# Suggested Git workflow

Start on `main`. Create a focused branch for each stage, commit meaningful progress, then merge with a Pull Request:
- `eda-and-data-quality`
- `data-merging`
- `feature-engineering`
- `linear-regression-model`
- `model-evaluation`
- `dashboard`
- `documentation`

Example:
```bash
git switch -c eda-and-data-quality
git add .
git commit -m "Add initial dataset quality analysis"
git push -u origin eda-and-data-quality
```
Open a Pull Request on GitHub and merge it into `main` after review.
