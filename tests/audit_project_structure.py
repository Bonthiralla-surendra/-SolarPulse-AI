"""
Phase 15 Task 2: Project Structure Audit Script
Inspects all required categories across datasets, notebooks, modules,
models, tests, documentation, and config files.
"""

from pathlib import Path

root = Path('.')
categories = {
    'Root Configuration & Readme': [
        root / 'README.md',
        root / 'requirements.txt',
        root / '.gitignore'
    ],
    'Raw Datasets (data/raw)': list((root / 'data' / 'raw').glob('*')) if (root / 'data' / 'raw').exists() else [],
    'Processed Datasets (data/processed)': list((root / 'data' / 'processed').glob('*.csv')) if (root / 'data' / 'processed').exists() else [],
    'Jupyter Notebooks (notebooks)': list((root / 'notebooks').glob('*.ipynb')) if (root / 'notebooks').exists() else [],
    'Backend Modules (backend)': [p for p in (root / 'backend').rglob('*.py') if '__pycache__' not in str(p)],
    'Frontend Modules (frontend)': [p for p in (root / 'frontend').rglob('*.py') if '__pycache__' not in str(p)],
    'Saved ML Models (saved_models)': list((root / 'saved_models').glob('*')),
    'Automated Tests (tests)': [p for p in (root / 'tests').glob('*.py') if '__pycache__' not in str(p)],
    'Documentation Reports (docs)': list((root / 'docs').glob('*.md'))
}

print("=" * 80)
print("PHASE 15 TASK 2: COMPLETE PROJECT STRUCTURE AUDIT REPORT")
print("=" * 80)

for cat_name, items in categories.items():
    print(f"\n{cat_name} ({len(items)} items):")
    for item in sorted(items, key=lambda x: str(x)):
        p = Path(item)
        if p.exists() and p.is_file():
            size_kb = p.stat().st_size / 1024
            if size_kb >= 1024:
                size_str = f"{size_kb/1024:.2f} MB"
            else:
                size_str = f"{size_kb:.1f} KB"
            print(f"  - {p.as_posix():<58} [{size_str:>9}]")
        elif p.exists() and p.is_dir():
            print(f"  - {p.as_posix():<58} [DIRECTORY]")
        else:
            print(f"  - {str(item):<58} [NOT FOUND]")

git_dir = root / '.git'
is_git = git_dir.exists() and git_dir.is_dir()
print("\n" + "=" * 80)
print(f"Git Repository Initialization Status: {'INITIALIZED (.git directory present)' if is_git else 'NOT INITIALIZED (no .git directory)'}")
print("=" * 80)
