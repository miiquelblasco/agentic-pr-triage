import os  
import time

import requests
from dotenv import load_dotenv  # NUEVO: acordado, antes estaba en check_repos.py

load_dotenv()
token = os.getenv('GITHUB_TOKEN')
if token is None:
    raise ValueError("No se ha encontrado GITHUB_TOKEN en el .env")

headers = {"Authorization": f"Bearer {token}",
           "Accept": "application/vnd.github+json",
           "X-GitHub-Api-Version": "2026-03-10"
           }


def get_repo_reint(url, params=None, timeout=10):
    for intento in range(3):
        espera = 60 * 2 ** intento  
        try:
            response = requests.get(url, params=params, headers=headers,
                                    timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError): 
            print(f'Sin respuesta, reintento en {espera} segundos')  
            time.sleep(espera)  
            continue  
        except requests.exceptions.RequestException as e:
            print(f'Error no recuperable: {e}')  
            return None

        codigo = response.status_code
        if codigo == 200:
            try:
                datos = response.json()
            except requests.exceptions.JSONDecodeError:
                print("La respuesta obtenida no es un JSON, reintentamos...")
                time.sleep(espera)  
                continue  
            if datos.get("incomplete_results") is True:
                print("Resultados incompletos, reintentamos...")
                time.sleep(espera)  
                continue  
            return datos

        if codigo == 403 or codigo == 429:
            mensaje = response.json().get("message", "")  
            retry_after = response.headers.get("retry-after") 
            restantes = response.headers.get("x-ratelimit-remaining")  
            reset = response.headers.get("x-ratelimit-reset")  
            if "SECONDARY RATE LIMIT" in mensaje.upper() or codigo == 429:  
                if retry_after: 
                    espera = int(retry_after)
            elif restantes == "0":  
                espera = int(reset) - int(time.time()) + 1  
                print(f"Error 403 sin relación con límites: {mensaje}") 
                return None
            print(f"Límite alcanzado, espero {espera} s (intento {intento + 1})")  # NUEVO
            time.sleep(espera) 
            continue  

        if codigo >= 500: 
            print(f"Error {codigo} de GitHub, reintento en {espera} s")
            time.sleep(espera)
            continue

        print(f"Error {codigo}: {response.json().get('message', '')}")  
        return None

    print("Agotados los intentos") 
    return None
