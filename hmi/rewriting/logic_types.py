"""The nine logic change types and the LLM labelling prompt (Section 5.2, Appendix I)."""
from __future__ import annotations

from .llm import CLASSIFY_MODEL, chat, system_user

LOGIC_CHANGE_TYPES = {
    "Component_Swap": "A function, class, or method is swapped (e.g., `sum` -> `max`, `np.std` -> `np.var`).",
    "Data_Transformation": (
        "The data is changed *before* the main logic (e.g., `np.log(data)`, `data.T`, `data.pct_change()`, "
        "tokenizing data)."
    ),
    "Constraint_Change": (
        "A rule, parameter, or logical condition is modified (e.g., loop step `range(..., 2)`, a regex, a SQL "
        "`UNIQUE` constraint)."
    ),
    "Logic_Reversal": (
        "The logic is inverted (e.g., `max` -> `min`, `sorted(...)` -> `sorted(..., reverse=True)`, swapping `x` and "
        "`y` variables)."
    ),
    "Operator_Change": "A single mathematical or logical operator is swapped (e.g., `^` -> `+`, `==` -> `!=`).",
    "Operation_Order_Swap": (
        "The sequence of two or more operations is changed (e.g., `blur` then `gray` -> `gray` then `blur`)."
    ),
    "Constant_Swap": "A hard-coded constant is changed (e.g., `lowercase` -> `UPPERCASE`).",
    "Workflow_Modification": (
        "A more complex structural change, like adding a new library step (`zlib`) or changing output nesting."
    ),
    "Other": "Other types of logic changes that do not fit into the above categories.",
}

SYSTEM = "You are a helpful assistant that can tell what type of one logic change is made in the code rewriting."

_DEFINITIONS = "\n".join(f"{i}.  **{name}**: {text}" for i, (name, text) in enumerate(LOGIC_CHANGE_TYPES.items(), 1))

_EXAMPLES = """\
[EXAMPLE 1]
Original Code:
num_files = sum(my_list)
Rewritten Code:
num_files = max(my_list)

Category:
Component_Swap

---
[EXAMPLE 2]
Original Code:
`df['closing_price']`
Rewritten Code:
`df['closing_price'].pct_change().dropna()`

Category:
Data_Transformation

---
[EXAMPLE 3]
Original Code:
`sorted_list = sorted(list_input, key=lambda x: (math.degrees(x), x))`
Rewritten Code:
`sorted_list = sorted(list_input, key=lambda x: (math.degrees(x), x), reverse=True)`

Category:
Logic_Reversal

---
[EXAMPLE 4]
Original Code:
`blurred_img = img.filter(ImageFilter.GaussianBlur(blur_radius))`
`grey_img = cv2.cvtColor(np.array(blurred_img), cv2.COLOR_RGB2GRAY)`
Rewritten Code:
`grey_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)`
`grey_pil = Image.fromarray(grey_img, mode='L')`
`blurred_grey = grey_pil.filter(ImageFilter.GaussianBlur(blur_radius))`

Category:
Operation_Order_Swap

---"""

PROMPT = f"""
You are an expert code analyst. Your task is to classify the single, primary semantic change between an "Original Code" \
snippet and a "Rewritten Code" snippet.

You must choose one of the following {len(LOGIC_CHANGE_TYPES)} categories:
{_DEFINITIONS}

Respond with *only* the category label.

---
{_EXAMPLES}"""


def classify(original_code: str, rewritten_code: str) -> str:
    user = f"{PROMPT}\n[TASK TO CLASSIFY]\nOriginal Code:{original_code}\nRewritten Code:{rewritten_code}\nCategory:"
    label = chat(system_user(SYSTEM, user), model=CLASSIFY_MODEL).strip()
    if label not in LOGIC_CHANGE_TYPES:
        raise ValueError(f"Unexpected logic change type {label!r}")
    return label
