import requests, random
from enum import Enum
from threading import Lock
from typing import Dict, Tuple, Any
from codes.shared import analyze_batch
from codes.constants import ai_keys


# TODO:REMOVE THE API BEFORE UPLOAD GITHUB
class Constants(Enum):
    """Module-level constants used only by this writer-specific module.

    Note: there is also a `Constants` enum in `shared.py` for shared paths.
    """

    API_KEY = "---"
    URL = "---"
    INPUT = "dataset"
    OUTPUT = "output_writer"


def send_request(
    text_to_check: str, api_key: str = Constants.API_KEY.value
) -> Dict[str, Any]:
    """Send text to the Writer.ai detection endpoint and return the parsed JSON response.

    Args:
        text_to_check: Java source code to check for AI-origin.
        api_key: API key to include in the Authorization header (defaults to module constant).

    Returns:
        A dictionary parsed from the JSON response.

    Raises:
        Exception: when the HTTP request returns a non-200 status code.
    """

    if len(text_to_check) < 350:
        raise Exception(f"File is too small (must be at least 350 characters large).")

    code_parts = []
    responses = []

    # 350 characters is the minimum, 5000 is the maximum
    while len(text_to_check) > 5000:
        if len(text_to_check) > 5500:
            code_parts.append(text_to_check[:5000])
            text_to_check = text_to_check[5000:]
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
        response = requests.post(Constants.URL.value, json=payload, headers=headers)

        if response.status_code != 200:
            raise Exception(
                f"Prediction failed. Error:  {response.status_code} | {response.text}"
            )

        responses.append((len(part), response.json()))

    return responses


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


def extract_info_dict(filename: str, lst: list) -> Tuple[str, str, str, float]:
    """Convert the raw API response into the (filename, true_origin, pred_origin, ai_prob) tuple.

    Notes:
    - The Writer.ai API returns a `label` ("fake" implies AI) and a `score`.
    - We convert that into a predicted origin and an AI-probability. If the label is
      'human', we invert the score to produce a human-probability.
    - The 'true' origin is derived from the filename heuristically (looking for known AI provider substrings).
    """
    origin = "human"
    lowered = filename.lower()
    for k in ai_keys:
        if k in lowered:
            origin = "AI"
            break

    tuples = []

    for t in lst:
        prob = t[1]["score"]
        label = t[1]["label"]

        if label == "fake":
            pred_origin = "AI"
        else:
            pred_origin = "human"

        tuples.append((filename, origin, pred_origin, prob, t[0]))

    return tuples

