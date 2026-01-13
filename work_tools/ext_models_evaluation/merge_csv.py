from pathlib import Path
import os, csv

from codes.constants import ai_keys


def get_csv_filenames(input_dir: str):
    """Return a sorted list of absolute paths to .java files in `input_dir` (non-recursive).

    Args:
        input_dir: directory to search for .java files.

    Returns:
        Sorted list of absolute file paths as strings.
    """
    return [
        str(p.resolve()) for p in Path(input_dir).glob("*.csv")
    ]  # No change needed here.


def process_csv_gptzero(filenames: list[str]):
    rows = []

    for filename in filenames:
        # Read input file and skip empty/blank lines to avoid processing gaps
        with open(filename, "r", encoding="utf-8", newline="") as f:
            lines = [line for line in f if line.strip()]

        sizes = []
        ai_probs = []
        hum_probs = []
        mixed_probs = []
        total_size = 0
        total_ai_prob = 0
        total_hum_prob = 0
        total_mix_prob = 0

        for line in lines[1:]:
            values = line.split(",")
            filename = values[0]
            true_label = values[1]
            sizes.append(int(values[3]))
            total_size += int(values[3])
            ai_probs.append(float(values[5]))
            hum_probs.append(float(values[6]))
            mixed_probs.append(float(values[7]))

        for i in range(len(sizes)):
            weight = sizes[i] / total_size
            total_ai_prob += weight * ai_probs[i]
            total_hum_prob += weight * hum_probs[i]
            total_mix_prob += weight * mixed_probs[i]

        for i in ai_keys:
            if i in filename:
                origin = i
                break
        else:
            origin = "human"

        if total_ai_prob > total_hum_prob and total_ai_prob > total_mix_prob:
            pred_label = "AI"
            pred_prob = total_ai_prob
        elif total_hum_prob > total_ai_prob and total_hum_prob > total_mix_prob:
            pred_label = "human"
            pred_prob = total_hum_prob
        else:
            pred_label = "mixed"
            pred_prob = total_mix_prob

        rows.append((filename, true_label, pred_label, pred_prob, origin))
    return rows


def process_csv_writer(filenames: list[str]):
    """
    Expects csv files with a header and a tuple afterwards: (filename, true_label, pred_label, score, snippet_size)

    """
    rows = []

    for filename in filenames:
        # Read input file and skip empty/blank lines to avoid processing gaps
        with open(filename, "r", encoding="utf-8", newline="") as f:
            lines = [line for line in f if line.strip()]

        sizes = []
        scores = []
        labels = []
        total_size = 0
        total_ai_prob = 0
        total_hum_prob = 0

        # Input: (filename, true_label, pred_label, score, snippet_size)

        for line in lines[1:]:
            values = line.split(",")
            filename = values[0]
            true_label = values[1]
            labels.append(values[2])
            scores.append(float(values[3]))
            sizes.append(int(values[4]))
            total_size += int(values[4])

        for i in range(len(sizes)):
            weight = sizes[i] / total_size

            if labels[i] == "AI":
                total_ai_prob += weight * scores[i]
            else:
                total_hum_prob += weight * scores[i]

        for i in ai_keys:
            if i in filename:
                origin = i
                break
        else:
            origin = "human"

        if total_ai_prob > total_hum_prob:
            pred_label = "AI"
            pred_prob = total_ai_prob
        else:
            pred_label = "human"
            pred_prob = total_hum_prob

        rows.append((filename, true_label, pred_label, pred_prob, origin))
    return rows


def process_csv_poe(filenames: list[str]):
    """
    Processing poe output. Also fits for sapling.

    Expects csv files with a header and a tuple afterwards: (filename, true_label, pred_label, ai_score)
    """

    rows = []

    for filename in filenames:
        # Read input file and skip empty/blank lines to avoid processing gaps
        with open(filename, "r", encoding="utf-8", newline="") as f:
            lines = [line for line in f if line.strip()]

        # Input: (filename, true_label, pred_label, ai_score)

        line = lines[1]
        values = line.split(",")
        filename = values[0]
        true_label = values[1]
        pred_label = values[2]
        ai_score = float(values[3])

        for i in ai_keys:
            if i in filename:
                origin = i
                break
        else:
            origin = "human"

        rows.append((filename, true_label, pred_label, ai_score, origin))
    return rows


def process_csvs(input_dir: str, process_csv_function):
    """
    Docstring for process_csvs

    :param input_dir: Description
    :type input_dir: str
    :param process_csv_function: A function that takes as input [filenames] list and outputs a list of tuples:
      [(filename, true_label, pred_label, pred_prob, origin)]
    """
    filenames = get_csv_filenames(input_dir=input_dir)
    rows = process_csv_function(filenames=filenames)

    for i in range(100):
        if not os.path.exists(f"summary_{i}.csv"):
            out = f"summary_{i}.csv"
            break
    else:
        out = "summary.csv"

    # Open with newline='' and explicit encoding to prevent extra blank lines on Windows
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        # Write header (always recreate file, so header should be present)
        # header = ("filename", "true_label", "pred_label", "pred_prob", "origin")
        header = ("filename", "true_label", "pred_label", "ai_score")
        writer.writerow(header)
        for row in rows:
            writer.writerow([("" if v is None else v) for v in row])


if __name__ == "__main__":
    process_csvs(input_dir="output_codespy", process_csv_function=process_csv_poe)
