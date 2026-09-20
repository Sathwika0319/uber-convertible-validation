import os
import time

import requests


UA = {"User-Agent": os.environ.get("SEC_USER_AGENT", "Your Name your@email.com")}


def sec_get(url):
    time.sleep(0.15)
    response = requests.get(url, headers=UA, timeout=30)
    response.raise_for_status()
    return response


def folder_files(folder_url):
    payload = sec_get(folder_url + "/index.json").json()
    return [item["name"] for item in payload["directory"]["item"]]