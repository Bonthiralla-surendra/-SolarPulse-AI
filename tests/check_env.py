import sys
import importlib

print(f"Python Version: {sys.version}")
print(f"Python Executable: {sys.executable}")
is_venv = getattr(sys, "base_prefix", sys.prefix) != sys.prefix
print(f"Virtual Environment Active: {is_venv}")
print(f"Prefix: {sys.prefix}")
print(f"Base Prefix: {getattr(sys, 'base_prefix', sys.prefix)}")

packages = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("plotly", "plotly"),
    ("scikit-learn", "sklearn"),
    ("streamlit", "streamlit"),
    ("joblib", "joblib"),
    ("scipy", "scipy"),
    ("jupyter", "jupyter"),
    ("fastapi", "fastapi"),
    ("pydantic", "pydantic"),
    ("pytest", "pytest"),
]

print("\n=== PACKAGE VERIFICATION ===")
all_ok = True
for display_name, import_name in packages:
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, "__version__", "Installed")
        print(f"  [OK] {display_name:<15}: {ver}")
    except ImportError as e:
        print(f"  [MISSING] {display_name:<15}: Not installed ({e})")
        all_ok = False

if all_ok:
    print("\nAll required libraries are installed successfully!")
else:
    print("\nSome libraries are missing.")
