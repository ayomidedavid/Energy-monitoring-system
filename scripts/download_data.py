"""Download AMPds dataset via Kaggle API or CLI.

This script attempts the following, in order:
1. Load credentials from environment or ~/.kaggle/kaggle.json
2. Use the `kaggle` Python package (preferred)
3. Fall back to the `kaggle` CLI if available

If none are available, prints instructions to configure credentials.
"""
import os
import subprocess
import sys
import json

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
os.makedirs(DATA_DIR, exist_ok=True)

DATASET = 'programmerrdai/ampds-the-almanac-of-minutely-power-dataset'


def load_kaggle_creds_from_file():
    cfg = os.path.join(os.path.expanduser('~'), '.kaggle', 'kaggle.json')
    if os.path.exists(cfg):
        try:
            with open(cfg, 'r', encoding='utf-8') as f:
                j = json.load(f)
            user = j.get('username') or j.get('user') or j.get('KAGGLE_USERNAME')
            key = j.get('key') or j.get('KAGGLE_KEY')
            if user and key:
                os.environ.setdefault('KAGGLE_USERNAME', user)
                os.environ.setdefault('KAGGLE_KEY', key)
                return True
        except Exception as e:
            print('Failed to read kaggle.json:', e)
    return False


def have_kaggle_creds():
    if os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY'):
        return True
    return load_kaggle_creds_from_file()


def download_with_kaggle_package():
    try:
        from kaggle import api
    except Exception:
        print('kaggle Python package not available. Install with `pip install kaggle`')
        return False
    try:
        print('Attempting download via kaggle Python package...')
        api.dataset_download_files(DATASET, path=DATA_DIR, unzip=True)
        print('Downloaded and unzipped to', DATA_DIR)
        return True
    except Exception as e:
        print('kaggle API download failed:', e)
        return False


def download_with_cli():
    try:
        print('Attempting download via kaggle CLI...')
        subprocess.check_call(['kaggle', 'datasets', 'download', '-d', DATASET, '--path', DATA_DIR, '--unzip'])
        print('Downloaded and unzipped to', DATA_DIR)
        return True
    except FileNotFoundError:
        print('kaggle CLI not found on PATH.')
        return False
    except subprocess.CalledProcessError as e:
        print('kaggle CLI failed:', e)
        return False


def main():
    creds = have_kaggle_creds()
    if not creds:
        print('Kaggle credentials not found.')
        print('Place your kaggle.json in', os.path.join(os.path.expanduser('~'), '.kaggle'))
        print('Or set environment variables KAGGLE_USERNAME and KAGGLE_KEY.')
        print('You can also manually download AMPds and place files into the data/ folder.')
        return

    # Try Python package first
    if download_with_kaggle_package():
        return

    # Fallback to CLI
    if download_with_cli():
        return

    print('All download attempts failed. Ensure credentials and network access are available.')


if __name__ == '__main__':
    main()
