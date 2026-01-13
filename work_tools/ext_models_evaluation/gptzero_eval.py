import code
import requests, os, csv, shutil, traceback, random
from enum import Enum
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Dict, Tuple, Any
from typing import Callable, Dict, Tuple, Any, Optional, List, Union, Iterable
from codes.shared import analyze_batch
from codes.constants import ai_keys


# TODO:REMOVE THE API BEFORE UPLOAD GITHUB
class Constants(Enum):
    """Module-level constants used only by this writer-specific module.

    Note: there is also a `Constants` enum in `shared.py` for shared paths.
    """

    API_KEY = "---"
    URL = "---"
    INPUT = "input_gptzero"
    OUTPUT = "output_gptzero"


GLOBAL_ERROR_LOCK = Lock()


# Type aliases for callable parameters used by analyze_file/analyze_batch
# send_req_function(text: str, api_key: str) -> Dict[str, Any]
SendReq = Callable[[str, str], Dict[str, Any]]

# extract_info_function(filename: str, response: dict) -> (filename, true_origin, pred_origin, ai_prob)
ExtractInfo = Callable[[str, Dict[str, Any]], Tuple[str, str, str, float]]

Row = Tuple[Any, ...]
Rows = Union[Row, Iterable[Row]]
# log_result callback: accepts rows (single or iterable) and an output directory
LogResult = Callable[[Rows, str], None]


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

    code_parts = []
    responses = []

    # 50000 is the maximum
    while len(text_to_check) > 150000:
        code_parts.append(text_to_check[:150000])
        text_to_check = text_to_check[150000:]
    else:
        code_parts.append(text_to_check)

    for part in code_parts:
        payload = {"document": part}
        headers = {
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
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
        payload = {"document": part}
        headers = {
            "x-api-key": "-----",
            "Content-Type": "application/json",
            "Accept": "application/json",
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
        ai_prob = t[1]["documents"][0]["average_generated_prob"]
        ai = t[1]["documents"][0]["class_probabilities"]["ai"]
        hum = t[1]["documents"][0]["class_probabilities"]["human"]
        mixed = t[1]["documents"][0]["class_probabilities"]["mixed"]
        confidence = t[1]["documents"][0]["confidence_score"]

        if ai >= hum and ai >= mixed:
            pred_label = "AI"
        elif hum >= ai and hum >= mixed:
            pred_label = "human"
        else:
            pred_label = "mixed"

        tuples.append(
            (filename, origin, pred_label, t[0], ai_prob, ai, hum, mixed, confidence)
        )

    return tuples


def log_result_gpt(rows: Rows, output_dir: str):
    """Write one or more result rows to per-file CSV(s) in `output_dir`.

    - If `rows` is a single tuple (e.g. ('somcode.java', ...)) it writes one CSV named
      after the first element's stem (somcode.csv).
    - If `rows` is an iterable of tuples it writes all rows to a single CSV file whose
      name is derived from the first row's first element.

      Recommended structure:
      `(filename, true_label, predicted_label, score, snippet_size)`
    """

    # Normalize to a list of rows
    if isinstance(rows, tuple) and (not rows or not isinstance(rows[0], (tuple, list))):
        rows_list: List[Row] = [rows]  # single-row case
    else:
        rows_list = list(rows)

    if not rows_list:
        return

    os.makedirs(output_dir, exist_ok=True)

    # Derive output filename from the first row's first element (use Path.stem)
    first_item = rows_list[0][0]
    stem = Path(str(first_item)).stem
    out_path = Path(output_dir) / f"{stem}.csv"

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        # Write header (always recreate file, so header should be present)
        header = (
            "filename",
            "true_label",
            "pred_label",
            "snippet_size",
            "avg_gen_prob",
            "ai_prob",
            "hum_prob",
            "mixed_prob",
            "confidence_score",
        )
        writer.writerow(header)
        for row in rows_list:
            writer.writerow([("" if v is None else v) for v in row])

