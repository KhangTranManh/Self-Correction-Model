def uncollapse(digits):
    """
    Splits a collapsed string of English digits back into individual words.
    Handles overlapping cases like 'eightsix' -> 'eight six' and 'twone' -> 'two one'.
    """
    mapping = [
        "zero", "one", "two", "three", "four",
        "five", "six", "seven", "eight", "nine"
    ]

    # Find all occurrences of all digit words and their starting indices
    found_words = []
    for word in mapping:
        start = 0
        while True:
            idx = digits.find(word, start)
            if idx == -1:
                break
            found_words.append((idx, word))
            # Move forward by 1 to catch overlapping words like 'twone'
            start = idx + 1

    # Sort by starting index
    found_words.sort()

    # The logic for "uncollapsing" in this context is to identify
    # every word that starts at a position that is not "inside"
    # a previous word's start.
    # However, the standard interpretation for this specific kata
    # (based on the examples) is to find all words that start at
    # indices that are not already occupied by the start of a
    # previous word.

    # Actually, looking at the examples:
    # 'eightsix' -> 'eight' (0), 'six' (5)
    # 'twone' -> 'two' (0), 'one' (2)
    # The rule is: a word is included if its start index is
    # greater than the start index of the previous word.

    if not found_words:
        return ""

    result = []
    last_start = -1

    for idx, word in found_words:
        if idx > last_start:
            result.append(word)
            last_start = idx

    return " ".join(result)
