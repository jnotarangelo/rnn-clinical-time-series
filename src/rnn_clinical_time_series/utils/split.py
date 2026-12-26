from sklearn.model_selection import train_test_split

from rnn_clinical_time_series.utils.seed import set_seed, DEFAULT_SEED
from rnn_clinical_time_series.data.ecg_recording_loader import CLASSES, load_labels, PROJECT_ROOT

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

generator = set_seed()

def stratified_split(labels: dict[str, str]) -> tuple[list[str], list[str], list[str], list[str], list[str], list[str]]:
    """
    Split the dataset into train, validation and test sets, using stratified sampling and with a 70|10|20 split.
    :param labels: Dict with patient ids as keys and labels as values
    :return: train, val, test split
    """
    record_ids = sorted(labels.keys())
    y = [labels[r] for r in record_ids]
    # Test split: 20% in test split
    X_tmp, X_test, y_tmp, y_test = train_test_split(record_ids, y, test_size=0.2, shuffle=True, stratify=y, random_state=DEFAULT_SEED)

    # Train val split: 70% in train split and 10% in val split
    X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.125, shuffle=True, stratify=y_tmp, random_state=DEFAULT_SEED)

    return X_train, X_val, X_test, y_train, y_val, y_test

def save_ids(name: str, ids: list[str]) -> None:
    """
    Save the ids list into a txt file.
    :param name: file name
    :param ids: list of ids
    :return: None
    """
    (PROCESSED_DIR / name).write_text("\n".join(ids))

def load_ids(name: str) -> list[str]:
    """
    Load the ids txt file into a list of ids.
    :param name: file name
    :return: a list of ids
    """
    return (PROCESSED_DIR / name).read_text().splitlines()
