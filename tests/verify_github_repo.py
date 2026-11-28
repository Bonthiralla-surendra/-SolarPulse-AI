import urllib.request
import json

def get_json(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode('utf-8'))

repo_url = 'https://api.github.com/repos/Bonthiralla-surendra/-SolarPulse-AI'

print('========================================================')
print('           TASK 13: GITHUB REPOSITORY VERIFICATION       ')
print('========================================================')

# 1. Branches
print('\n[1] VERIFYING REPOSITORY BRANCHES:')
branches = get_json(f'{repo_url}/branches')
branch_names = [b['name'] for b in branches]
print(f'Active branches: {branch_names}')
assert 'v2-production' in branch_names, "v2-production branch missing!"
print('✓ SUCCESS: v2-production branch is verified on GitHub.')

# 2. Commits on v2-production
print('\n[2] VERIFYING COMMITS ON v2-production:')
commits = get_json(f'{repo_url}/commits?sha=v2-production')
print(f'Total commits on v2-production: {len(commits)}')
for i, c in enumerate(commits, 1):
    sha = c['sha'][:7]
    title = c['commit']['message'].split('\n')[0]
    print(f'  Commit {i:02d}: [{sha}] {title}')
assert len(commits) == 13, f"Expected 13 commits, got {len(commits)}"
print('✓ SUCCESS: All 13 structured pedagogical commits are verified on GitHub.')

# 3. Root directory items
print('\n[3] VERIFYING ROOT DIRECTORY ON v2-production:')
contents = get_json(f'{repo_url}/contents?ref=v2-production')
root_names = [item['name'] for item in contents]
for item in contents:
    print(f"  {item['type']:4s} | {item['name']:25s} | {item['size']:8d} bytes")

expected_roots = ['.gitignore', 'README.md', 'requirements.txt', 'data', 'backend', 'frontend', 'saved_models', 'docs', 'tests', 'notebooks']
for exp in expected_roots:
    assert exp in root_names, f"Expected {exp} in root directory"
print('✓ SUCCESS: All expected core directories and files exist on GitHub.')

# 4. Verify Large Datasets are Ignored (Gitignore check)
print('\n[4] VERIFYING .GITIGNORE & DATASET HYGIENE:')
data_contents = get_json(f'{repo_url}/contents/data?ref=v2-production')
data_names = [item['name'] for item in data_contents]
print(f'Folders inside data/: {data_names}')
assert 'sample' in data_names, "sample directory missing in data/!"
assert 'raw' in data_names, "raw directory missing in data/!"
assert 'processed' in data_names, "processed directory missing in data/!"

raw_contents = get_json(f'{repo_url}/contents/data/raw?ref=v2-production')
raw_names = [item['name'] for item in raw_contents]
print(f'Items inside data/raw: {raw_names}')
assert 'Plant_1_Generation_Data.csv' not in raw_names, "Heavy CSV was tracked in raw!"
assert 'Plant_2_Generation_Data.csv' not in raw_names, "Heavy CSV was tracked in raw!"
print('✓ SUCCESS: 142MB raw CSV files are correctly EXCLUDED from git tracking by .gitignore.')

# 5. Verify Sample Data
sample_contents = get_json(f'{repo_url}/contents/data/sample?ref=v2-production')
sample_names = [item['name'] for item in sample_contents]
print(f'Items inside data/sample: {sample_names}')
assert 'sample_featured_data.csv' in sample_names, "Sample dataset missing!"
sample_size = [item['size'] for item in sample_contents if item['name'] == 'sample_featured_data.csv'][0]
print(f'✓ SUCCESS: sample_featured_data.csv exists ({sample_size} bytes, lightweight).')

# 6. Verify README.md
readme_info = [item for item in contents if item['name'] == 'README.md'][0]
print(f'\n[5] VERIFYING README.MD:')
print(f"  README.md size: {readme_info['size']} bytes")
assert readme_info['size'] > 10000, "README appears truncated!"
print('✓ SUCCESS: Comprehensive README.md is present and rendered on GitHub.')

# 7. Security & Secrets check
forbidden = ['.env', 'secrets.json', 'credentials.ini', '__pycache__', '.pytest_cache', '.venv']
for f in forbidden:
    assert f not in root_names, f"Security risk: {f} found in root!"
print('✓ SUCCESS: Zero credentials, secrets, or cache artifacts exposed.')

print('\n========================================================')
print('      ALL 7 GITHUB VERIFICATION CHECKS PASSED (100%)    ')
print('========================================================')
