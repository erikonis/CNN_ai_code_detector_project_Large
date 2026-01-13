import openai
import codes.shared as shared
from enum import Enum
from enum import Enum
from typing import Dict, Tuple, Any
import re
from pathlib import Path
import os
from codes.constants import ai_keys


# TODO:REMOVE THE API BEFORE UPLOAD GITHUB
class Constants(Enum):
    """Module-level constants used only by this writer-specific module.

    Note: there is also a `Constants` enum in `shared.py` for shared paths.
    """

    API_KEY = "---"
    URL = "---"
    INPUT = "dataset"
    OUTPUT = "output_poe"
    FAILED = "failed_extract"


def send_request(text_to_check: str, api_key: str = Constants.API_KEY.value):
    client = openai.OpenAI(
        api_key=api_key,
        base_url=Constants.URL.value,
    )

    chat = client.chat.completions.create(
        model="ai-code-detector",
        messages=[
            {
                "role": "system",
                "content": "Keep your messages short, answer how likely the given code is generated using AI."
                "Provide the predicted label (`Human` or `AI`) and give the score for AI-involvement in percentage, as in the examples: "
                "Predicted Origin: `Human`, AI score: `10%` \n"
                "Predicted Origin: `AI`, AI score: `60%`",
            },
            {
                "role": "user",
                "content": text_to_check,
            },
        ],
    )

    print(chat.choices[0].message.content)
    # print(text_to_check)
    return chat.choices[0].message.content


def extract_info(filename: str, response: str) -> Tuple[str, str, str, float]:
    origin = "human"
    lowered = filename.lower()
    for k in ai_keys:
        if k in lowered:
            origin = "AI"
            break

    pattern = r"Predicted Origin: `(.+?)`, AI score: `(.+?)%`"

    try:
        match = re.search(pattern, response)

        # If we don't even find the expected structure, treat that as a
        # parse failure so the raw response is persisted for inspection.
        if not match:
            raise ValueError("Response did not match expected pattern")

        pred_origin = match.group(1)
        prob = int(match.group(2))

        if pred_origin not in ["Human", "AI"]:
            raise ValueError(
                f"The outputed label is incorrect. Expected: `AI` or `Human`, got: `{pred_origin}`."
            )

        if not 0 <= prob <= 100:
            raise ValueError(
                f"The given probability is incorrect. Expected bounds: [0, 100]. Probability: {prob}"
            )

        prob /= 100

        tup = (filename, origin, pred_origin, prob)
    except Exception as e:
        # Persist the raw model response for debugging/forensic purposes.
        stem = Path(filename).stem
        output_dir = os.path.join(Constants.OUTPUT.value, Constants.FAILED.value)
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, stem + ".txt")
        # Write using UTF-8 and a simple placeholder if response is falsy.
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(response if response else "NO RESPONSE PROVIDED!")
        # Re-raise so upstream code (shared.py) can do its logging/handling.
        raise e

    return tup

