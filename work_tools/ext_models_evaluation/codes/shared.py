from typing import Callable, Tuple, Any, Iterable, Union, List
import os, csv, shutil, traceback
from enum import Enum
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, Event
from typing import Callable, Dict, Tuple, Any, Optional

# Type aliases for callable parameters used by analyze_file/analyze_batch
# send_req_function(text: str, api_key: str) -> Dict[str, Any]
SendReq = Callable[[str, str], Dict[str, Any]]

# extract_info_function(filename: str, response: dict) -> (filename, true_origin, pred_origin, ai_prob)
ExtractInfo = Callable[[str, Dict[str, Any]], Tuple[str, str, str, float]]

Row = Tuple[Any, ...]
Rows = Union[Row, Iterable[Row]]
# log_result callback: accepts rows (single or iterable) and an output directory
LogResult = Callable[[Rows, str], None]


class Constants(Enum):
    ERROR_LOG = "errors.log"
    ANALYZED_DIR = "analyzed"


GLOBAL_ERROR_LOCK = Lock()
# Global cooperative stop event: set when a graceful shutdown/cancellation is requested
STOP_EVENT = Event()


def get_java_filenames(input_dir: str):
    """Return a sorted list of absolute paths to .java files in `input_dir` (non-recursive).

    Args:
        input_dir: directory to search for .java files.

    Returns:
        Sorted list of absolute file paths as strings.
    """
    return [str(p.resolve()) for p in Path(input_dir).glob("*.java")]


def read_java_file(file: str) -> str:
    """Read and return the contents of a Java file."""

    with open(file, "r", encoding="utf-8") as f:
        content = f.read()
    return content


def log_result(rows: Rows, output_dir: str):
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
            "predicted_label",
            "ai_score",
            # "snippet_size",
        )
        writer.writerow(header)
        for row in rows_list:
            writer.writerow([("" if v is None else v) for v in row])


def log_error(e: Exception, message: str):
    """Thread-safe error logging to the errors file.

    Writes a timestamp, the exception summary and full traceback, and an additional
    message provided by the caller. Uses a global threading.Lock to prevent
    concurrent writes from interleaving.
    """
    # Locking the file so other workers can't write into it at the same time.
    with GLOBAL_ERROR_LOCK:
        with open(Constants.ERROR_LOG.value, "a", encoding="utf-8", newline="") as f:
            f.write("* ------------- ERROR -------------- *\n")
            f.write(f"DATE: {datetime.now(timezone.utc).isoformat()}\n")
            # brief exception summary
            f.write("EXCEPTION: " + repr(e) + "\n")
            # full traceback (works inside an except block where e was caught)
            f.write("TRACEBACK:\n")
            f.write("".join(traceback.format_exception(type(e), e, e.__traceback__)))
            f.write("\n====== MESSAGE ======\n")
            f.write(str(message) + "\n\n")


def analyze_file(
    file: str,
    output_dir: str,
    send_req_function: SendReq,
    extract_info_function: ExtractInfo,
    API: str,
    log_result_function: LogResult = log_result,
) -> Optional[Tuple[str, str, str, float]]:
    # Cooperative cancellation: if STOP_EVENT is set we should exit early.
    if STOP_EVENT.is_set():
        return None

    try:
        content = read_java_file(file)
        if STOP_EVENT.is_set():
            return None

        # Note: the send function may block on network I/O; ensure it uses timeouts or
        # cooperates with STOP_EVENT if possible.
        response = send_req_function(content, API)
        if STOP_EVENT.is_set():
            return None

        tuples = extract_info_function(os.path.basename(file), response)
        if STOP_EVENT.is_set():
            return None

        # Use the injected logging function (allows tests or other callers to override)
        log_result_function(tuples, output_dir)

        # After analyzing file, move it to the analyzed directory so it isn't processed again.
        analyzed_dir = os.path.join(os.path.dirname(file), Constants.ANALYZED_DIR.value)
        os.makedirs(analyzed_dir, exist_ok=True)
        shutil.move(
            file,
            os.path.join(analyzed_dir, os.path.basename(file)),
        )

        return tuples

    except Exception as e:
        log_error(e, f"Occured with file: {file}.")
        return None


def analyze_batch(
    input_dir: str,
    output_dir: str,
    send_req_function: SendReq,
    extract_info_function: ExtractInfo,
    API: str,
    log_result_function: LogResult = log_result,
) -> None:
    """Process all .java files in `input_dir` concurrently.

    Each file is analyzed via `send_req_function` and `extract_info_function` and
    the per-file result is written into `output_dir` as a CSV. Processed files are
    moved into an `analyzed` subdirectory to avoid re-processing.

    Args:
        input_dir: directory containing .java files to analyze.
        output_dir: directory to write per-file CSV results into.
        send_req_function: callable(text, API) -> dict that performs the remote detection.
        extract_info_function: callable(filename, response_dict) -> tuple with (filename, true_origin, pred_origin, ai_prob).
        API: API key or identifier to pass to send_req_function.
    """
    os.makedirs(output_dir, exist_ok=True)

    files = get_java_filenames(input_dir)
    print(files)
    print(input_dir)

    # Submit all files to a thread pool; handle results as they complete.
    exec = ThreadPoolExecutor(max_workers=1)
    futures = {
        exec.submit(
            analyze_file,
            file,
            output_dir,
            send_req_function,
            extract_info_function,
            API,
            log_result_function,
        ): file
        for file in files
    }
    try:
        for fut in as_completed(futures):
            # If a stop was requested, break out and cancel pending jobs.
            if STOP_EVENT.is_set():
                break

            fi = futures[fut]
            try:
                res = fut.result()
            except Exception as e:
                # Log unexpected exceptions from the worker
                log_error(e, f"Unhandled exception processing {fi}")
                continue
            # res == None indicates the worker already logged the error or was cancelled
            if res is None:
                continue
    except KeyboardInterrupt:
        # Main thread received Ctrl+C: request cooperative stop and cancel pending futures.
        STOP_EVENT.set()
        for fut in futures:
            try:
                fut.cancel()
            except Exception:
                pass
    finally:
        # Ensure executor is shut down. Do not wait for long-running workers to finish.
        exec.shutdown(wait=False)


if __name__ == "__main__":
    print(read_java_file("input_writer/s214200673.java"))
