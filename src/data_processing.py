import re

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
    coincidencia = re.fullmatch(
        r"https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)/pull/([1-9][0-9]*)/?",
        url.strip()
    )
    if not coincidencia:
        raise ValueError("Introduce una URL de PR público con el formato https://github.com/organización/repositorio/pull/123.")
    owner, repo, numero = coincidencia.groups()
    api = f'https://api.github.com/repos/{owner}/{repo}'
    with requests.Session() as sesion:
        def consultar(ruta, params=None):
            respuesta = sesion.get(api + ruta, params=params, timeout=(5, 15))
            respuesta.raise_for_status()
            return respuesta.json()

        pr = consultar(f'/pulls/{numero}')
        ficheros = consultar(f'/pulls/{numero}/files', {'per_page': 100})
        repositorio = consultar('')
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
