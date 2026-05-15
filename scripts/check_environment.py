from pathlib import Path
import importlib

required = [
    'numpy', 'pandas', 'matplotlib', 'seaborn', 'scipy', 'sklearn',
    'statsmodels', 'pyarrow', 'joblib'
]
missing = []
for package in required:
    if importlib.util.find_spec(package) is None:
        missing.append(package)

if missing:
    print('Missing packages:', ', '.join(missing))
    raise SystemExit(1)

raw = Path('data/raw')
files = list(raw.glob('*.parquet'))
print(f'Environment OK. Found {len(files)} parquet files in {raw.resolve()}')
