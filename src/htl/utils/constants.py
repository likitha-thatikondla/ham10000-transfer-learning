
"""
Project-wide constants for HAM10000 classification.
"""

# Canonical order of the seven HAM10000 lesion classes.
CLASS_NAMES = (
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
)

# Maps each class name to its corresponding integer label.
CLASS_TO_IDX = {
    class_name: index
    for index, class_name in enumerate(CLASS_NAMES)
}

# Reverse mapping: integer label to class name.
IDX_TO_CLASS = {
    index: class_name
    for class_name, index in CLASS_TO_IDX.items()
}

NUM_CLASSES = len(CLASS_NAMES)
