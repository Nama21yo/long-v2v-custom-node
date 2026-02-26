import os


_BASE_DIR = os.path.abspath(os.getcwd())
_INPUT_DIR = os.path.join(_BASE_DIR, "input")
_OUTPUT_DIR = os.path.join(_BASE_DIR, "output")
_TEMP_DIR = os.path.join(_BASE_DIR, "temp")


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def get_input_directory() -> str:
    return _ensure_dir(_INPUT_DIR)


def get_output_directory() -> str:
    return _ensure_dir(_OUTPUT_DIR)


def get_temp_directory() -> str:
    return _ensure_dir(_TEMP_DIR)


def get_annotated_filepath(filename: str) -> str:
    return os.path.join(get_input_directory(), filename)


def exists_annotated_filepath(filename: str) -> bool:
    return os.path.exists(get_annotated_filepath(filename))
