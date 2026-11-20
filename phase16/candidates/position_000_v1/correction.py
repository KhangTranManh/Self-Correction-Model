def remove_parentheses(s):
    depth = 0
    result = []
    for character in s:
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif depth == 0:
            result.append(character)
    return "".join(result)
