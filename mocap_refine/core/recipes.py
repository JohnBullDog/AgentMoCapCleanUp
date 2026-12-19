"""Recipes: named, validated settings sets saved in the project folder.

A recipe is the table from core/params.py plus a short note. Loading one re-validates it,
so a hand-edited or stale file cannot push out-of-range values into a clip.
"""

import json
import os
import re

from . import params as P


def recipes_dir(project_dir):
    return os.path.join(project_dir, '.mocap_refine', 'recipes')


def _safe_name(name):
    slug = re.sub(r'[^A-Za-z0-9_-]+', '-', name.strip()).strip('-')
    if not slug:
        raise ValueError('recipe name must contain letters or digits')
    return slug


def save_recipe(project_dir, name, table, note=''):
    validated = P.validate_table(table)
    d = recipes_dir(project_dir)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, _safe_name(name) + '.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'name': name, 'note': note, 'table': validated}, f, indent=2)
    return path


def load_recipe(path):
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    return {'name': data.get('name', os.path.basename(path)),
            'note': data.get('note', ''),
            'table': P.validate_table(data.get('table', {}))}


def list_recipes(project_dir):
    d = recipes_dir(project_dir)
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith('.json'))
