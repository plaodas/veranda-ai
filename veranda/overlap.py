"""Exact character overlap with the training text."""


class TrainingOverlap:
    def __init__(self, text):
        self.text = text
        self.eight = {text[i:i + 8] for i in range(len(text) - 7)}

    def score(self, text):
        windows = max(0, len(text) - 7)
        present = sum(text[i:i + 8] in self.eight for i in range(windows))
        low, high = (8 if present else 0), len(text)
        if not present:
            high = min(7, high)
        while low < high:
            length = (low + high + 1) // 2
            if any(
                (length < 8 or text[start:start + 8] in self.eight)
                and text[start:start + length] in self.text
                for start in range(len(text) - length + 1)
            ):
                low = length
            else:
                high = length - 1
        return {
            "longest_match": low, "matching_windows": present, "windows": windows,
            "eight_char_ratio": present / windows if windows else None,
        }


def reference_windows(text, offsets, width=120, count=16):
    starts = [
        start
        for left, right in zip(offsets, offsets[1:])
        for start in range(left, right - width + 1)
    ]
    if not starts:
        return []
    size = min(count, len(starts))
    indices = [i * (len(starts) - 1) // max(1, size - 1) for i in range(size)]
    return [{"offset": starts[index], "text": text[starts[index]:starts[index] + width]} for index in indices]
