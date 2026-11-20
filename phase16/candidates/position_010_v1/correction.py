def identify_weapon(character):
    pairs = {
        "Laval": "Shado Valious",
        "Cragger": "Vengdualize",
        "Lagravis": "Blazeprowlor",
        "Crominus": "Grandorius",
        "Tormak": "Tygafyre",
        "LiElla": "Roarburn",
    }
    if not isinstance(character, str) or character not in pairs:
        return "Not a character"
    return character + "-" + pairs[character]
