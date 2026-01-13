import writer_eval as writer_eval, gptzero_eval as gptzero_eval, sapling_eval as sapling_eval, poe_eval as poe_eval
import csv
import os
import concurrent.futures
from enum import Enum
import json
import sys
from typing import Callable

"""USAGE
    python batch_eval.py <send/process> <input> <output> <model_name>
"""


class Model(Enum):
    """
    MODEL = (<name_str>, <send_req_function>)
    """

    POE = ("poe", poe_eval.send_request, poe_eval.extract_info)
    WRITER = ("writer", writer_eval.send_request, writer_eval.extract_info_dict)
    SAPLING = ("sapling", sapling_eval.send_request, sapling_eval.extract_info)
    GPTZERO = ("gptzero", gptzero_eval.send_request, gptzero_eval.extract_info_dict)


enum_map = {model.value[0]: model for model in Model}


def send_codes(input: str, output: str, model: Model):
    """
    Sends in parallel the requests with the codes using API to
    the models in order to evaluate code.

    :param input: directory, containing java codes.
    :type input: str
    :param output: directory, where the json response files would be saved.
    :type output: str
    """
    java_path_pool = set()

    for filename in os.listdir(input):
        path = os.path.join(input, filename)
        if os.path.isfile(path) and filename.endswith(".java"):
            java_path_pool.add(path)

    os.makedirs(output, exist_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = []
        for filename in java_path_pool:
            out = os.path.join(
                output,
                f"{model.value[0]}_{os.path.splitext(os.path.basename(filename))[0]}.json",
            )

            futures.append(
                executor.submit(process_single_file, filename, out, model.value[1])
            )

        for future in futures:
            try:
                result = future.result()
            except Exception as e:
                print(" === Evaluation failed === \n", e)


def process_single_file(
    filename: str, output: str, request_f: Callable, api: str = None
):
    """
    Sending a single request using the API. It reads the given filename and send the string obtained. It obtains the answer though API and if sucessful registers it as json file.

    :param filename: which file to read and extract string to send the request.
    :type filename: str
    :param output: where the json file would be saved.
    :type output: str
    :param request_f: the function to be called upon request. Specific to model. E.g. "here/output.json"
    :type request_f: function
    :param api: API key. Optional. If not specified, default API key would be used.
    :type api: str
    """
    with open(filename, "r") as f:
        code = f.read()

    if api:
        answer = request_f(code, api)
    else:
        answer = request_f(code)

    if answer != None:

        with open(output, "r") as f:
            json.dump(answer, f, indent=4)

    else:
        raise Exception(
            "Evaluation failed due to a returned None from the API sending."
        )


def process_results(input: str, output: str, model: Model):
    """
    This function can be run after sending the codes for evaluation and obtaining all the necessary json files.

    :param input: The location of the json files (directory)
    :type input: str
    :param output: Where the csv files would be outputed.
    :type output: str
    :param model: model that was used. Either WRITER, SAPLING or GPTZERO from Model class.
    :type model: Model
    """

    results = _process_results(input, output, model)
    _generate_csv(results, output, model)


def _process_results(input: str, model: Model) -> dict:
    """
    Reads the .json files in the input directory and processes them to derive a dictionary in the format:
    {"<filename>" : ("<true_label>", "<pred_label>", "<ai_prob>")}

    :param input: Directory of the saved json files. It should be the output directory of the send_codes function.
    :type input: str
    :param model: The model used for code evaluation.
    :type model: Model
    :return: Dictionary
    :rtype: dict
    """

    results = {}
    extract_info = model.value[2]

    for filename in os.listdir(input):
        if os.path.isfile(filename) and filename.endswith(".json"):
            with open(filename, "r") as f:
                obj = json.load(f)
            name = os.path.splitext(os.path.basename(filename))[0]

            results[name] = extract_info(name, obj)

    return results


def _generate_csv(results: dict, output: str, model: Model):
    """Expected dict structure:
    "<file_name>" : (true_label, pred_label, ai_prob)

    Args:
        results - dictionary with the above structure
        output - where to save. Example: "dir/output1.csv"
    """

    # Example data to write to CSV
    rows = [["file_name", "true_label", "pred_label", "ai_prob"]]

    for filename, tup in results:
        rows.append([filename, tup[0], tup[1], tup[2]])

    # Create a CSV file
    with open(output, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 4:
        if sys.argv[1] == "send":
            try:
                send_codes(sys.argv[2], sys.argv[3], enum_map[sys.argv[4]])
            except Exception as e:
                print("Error! Wrong arguments. Error: " + str(e))
                raise e
        elif sys.argv[1] == "process":
            try:
                process_results(sys.argv[2], sys.argv[3], enum_map[sys.argv[4]])
            except Exception as e:
                print("Error! Wrong arguments. Error: " + str(e))
                raise e
    else:
        print("Too few arguments!")
