from click import password_option
from openai import api_key
import requests, random
from enum import Enum
from threading import Lock
from typing import Dict, Tuple, Any
from codes.shared import analyze_batch, log_result
from codes.constants import ai_keys
import time


# TODO:REMOVE THE API BEFORE UPLOAD GITHUB
class Constants(Enum):
    """Module-level constants used only by this writer-specific module.

    Note: there is also a `Constants` enum in `shared.py` for shared paths.
    """

    API_KEY = "----"
    URL = "----"
    INPUT = "dataset"
    OUTPUT = "output_codespy"


def send_request(
    text_to_check: str, api_key: str = Constants.API_KEY.value
) -> Dict[str, Any]:
    """Send text to the CodeSpy.ai detection endpoint and return the parsed JSON response.

    Args:
        text_to_check: Java source code to check for AI-origin.
        api_key: API key to include in the Authorization header (defaults to module constant).

    Returns:
        A dictionary parsed from the JSON response.

    Raises:
        Exception: when the HTTP request returns a non-200 status code.
    """

    if len(text_to_check) < 500:
        raise Exception(f"File is too small (must be at least 350 characters large).")

    payload = {
        "content": text_to_check,
        "lang": "ja",
        "privacy": 1,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/x-www-form-urlencoded",
        # "Accept": "application/json",
    }

    response = requests.post(Constants.URL.value, data=payload, headers=headers)
    time.sleep(6)
    print(response)
    print(response.json())
    return response.json()


def send_request_dummy(
    text_to_check: str, api_key: str = Constants.API_KEY.value, failure: bool = False
) -> Dict[str, Any]:
    """A deterministic dummy implementation of the API call used for testing/offline runs.

    Set `failure=False` to return a sample successful response; set `failure=True` to perform a real HTTP call.
    """
    if len(text_to_check) < 350:
        raise Exception(f"File is too small (must be at least 350 characters large).")

    code_parts = []
    responses = []

    while len(text_to_check) > 5000:
        if len(text_to_check) > 5350:
            code_parts.append(text_to_check[:5350])
            text_to_check = text_to_check[5350:]
        else:
            code_parts.append(text_to_check[:3000])
            text_to_check = text_to_check[3000:]
    else:
        code_parts.append(text_to_check)

    for part in code_parts:
        payload = {"input": part}
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        prob = random.random()
        label = random.choice(["real", "fake"])
        response = {"label": label, "score": prob}

        if failure:
            raise Exception(
                f"Prediction failed. Error:  {response.status_code} | {response.text}"
            )

        responses.append((len(part), response))
    return responses


def extract_info_dict(filename: str, dic: dict) -> Tuple[str, str, str, float]:
    """Convert the raw API response into the (filename, true_origin, pred_origin, ai_prob) tuple.

    Notes:
    - The CodeSpy.ai API returns a `score` of AI generation 0-100.
    - The 'true' origin is derived from the filename heuristically (looking for known AI provider substrings).
    """
    origin = "human"
    lowered = filename.lower()
    for k in ai_keys:
        if k in lowered:
            origin = "AI"
            break

    tuples = []

    prob = dic["data"]["result"] / 100
    label = "AI" if prob > 0.5 else "Human"

    tuples.append((filename, origin, label, prob))

    return tuples

