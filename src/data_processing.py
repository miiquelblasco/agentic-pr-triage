import pandas as pd
import requests


def crear_features(agente, tarea, lenguaje, licencia, estrellas, descripcion,
                   n_files, n_tests, n_nuevos, n_add, n_del):
    """Convierte los datos de un PR en las 13 columnas que espera el modelo."""
    return pd.DataFrame([{
        'agent': agente, 'task_type': tarea, 'repo_language': lenguaje, 'repo_license': licencia,
        'repo_stars': estrellas, 'body_len': len(descripcion),
        'n_files': n_files, 'n_additions': n_add, 'n_deletions': n_del,
        'pct_test_files': n_tests / n_files if n_files else 0,
        'pct_added_files': n_nuevos / n_files if n_files else 0,
        'pct_renamed_files': 0, 'pct_removed_files': 0,
    }])


def obtener_pr(url):
    """Pide a la API de GitHub los datos de un PR a partir de su URL."""
    owner, repo, _, numero = url.rstrip('/').split('/')[-4:]   # .../owner/repo/pull/123
    api = f'https://api.github.com/repos/{owner}/{repo}'
    pr = requests.get(f'{api}/pulls/{numero}').json()
    ficheros = requests.get(f'{api}/pulls/{numero}/files', params={'per_page': 100}).json()
    repositorio = requests.get(api).json()

    nombres = [f['filename'].lower() for f in ficheros]
    return {
        'lenguaje': repositorio['language'] or 'desconocido',            # vacío -> igual que en train
        'licencia': (repositorio['license'] or {}).get('spdx_id') or 'desconocido',
        'estrellas': repositorio['stargazers_count'],
        'descripcion': pr['body'] or '',
        'n_files': len(ficheros),
        'n_tests': sum('test' in n or 'spec' in n for n in nombres),
        'n_nuevos': sum(f['status'] == 'added' for f in ficheros),
        'n_add': pr['additions'],
        'n_del': pr['deletions'],
    }
