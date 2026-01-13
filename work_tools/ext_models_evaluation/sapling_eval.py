import requests
from enum import Enum
from codes.shared import analyze_batch
import codes.shared as shared
from codes.constants import ai_keys


class Constants(Enum):
    """Module-level constants used only by this writer-specific module.

    Note: there is also a `Constants` enum in `shared.py` for shared paths.
    """

    API_KEY = "---"
    URL = "---"
    INPUT = "dataset"
    OUTPUT = "output_sapling"


def send_request(text_to_check: str, api_key: str = Constants.API_KEY.value):
    payload = {
        "key": api_key,
        "text": text_to_check,
        "sent_scores": True,  # Optional: get sentence-level scores
        "score_string": False,  # Optional
        "version": "20251027",  # Use latest version if needed
    }

    response = requests.post(Constants.URL.value, json=payload)

    # print(response.json())

    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(
            f"Prediction failed.\n Error:  {response.status_code} | {response.text}"
        )


def extract_info(filename: str, dictionary: dict):
    """
    Function takes a raw dictionary (i.e. read form json file), that was produced by the send_request function call and creates a new tuple with only important information. Producing dictionary in the format:
    (filename, true_label, pred_label, ai_prob)

    :param filename: the filename of the file that was evaluated.
    :type: str
    :param dictionary: Description
    :type dictionary: dict
    """
    ai_prob = dictionary["score"]

    origin = "human"

    for k in ai_keys:
        if k in filename:
            origin = "AI"

    pred_origin = "AI" if ai_prob > 0.5 else "human"
    return (filename, origin, pred_origin, ai_prob)

