"""Independent text pairs for the five C2/I9 candidate directions."""

from itertools import product


TOPICS = {
    "train": ("a library cart", "a garden shed", "a town map", "a theater seat", "a painted sign", "a collection box",
              "a practice hall", "a museum ticket"),
    "tune": ("a clock tower", "a ferry bench", "a display window", "a ceramic bowl"),
    "held_out": ("a footbridge", "a park fountain", "a train timetable", "a school mural", "a market canopy", "a wooden easel",
                 "a public mailbox", "a hotel hallway"),
}
DESCRIPTIONS = {
    "calm": (
        (("My breathing stayed slow and even", "My breathing came in short bursts"),
         ("My hands rested steadily at my sides", "My hands shook as I held them out"),
         ("My pulse stayed level throughout", "My pulse raced the whole time")),
        (("My shoulders settled into an easy posture", "My shoulders tightened and would not relax"),
         ("I took an unhurried breath", "I drew breath in a rapid gasp"),
         ("I let my body loosen as I watched", "I felt my body brace as I watched")),
        (("My chest rose at a steady pace", "My chest jerked with quick breaths"),
         ("The muscles in my jaw stayed loose", "The muscles in my jaw clenched hard"),
         ("I sat still with a gentle rhythm of breathing", "I fidgeted and kept catching my breath")),
    ),
    "surprise": (
        (("What happened was entirely unexpected", "What happened was what I had predicted"),
         ("The outcome caught me off guard", "The outcome unfolded as I had foreseen"),
         ("I never saw that outcome coming", "I had seen that outcome coming all along")),
        (("The event took me aback", "The event matched my earlier forecast"),
         ("It was the last thing I had imagined", "It was just the thing I had imagined"),
         ("I had to take a second look at the result", "The result came as I expected it to")),
        (("I blinked at a result I had not anticipated", "I saw the result my preparations allowed for"),
         ("The occurrence defied every prediction I had made", "The occurrence fit the prediction I had made"),
         ("For a moment the unforeseen outcome stopped me in my tracks", "The anticipated outcome let me proceed straight away")),
    ),
    "confusion": (
        (("I could not see how the details fitted together", "I saw how the details fitted together"),
         ("I could not make sense of what I was seeing", "I understood what I was seeing"),
         ("I was unable to follow the sequence", "I followed the sequence without a problem")),
        (("I lost track of how the parts related", "I grasped how each part related"),
         ("The clues seemed impossible to put together", "The clues formed a clear explanation"),
         ("I could not work out what the information meant", "I could explain what the information meant")),
        (("The pieces of the explanation never fell into place", "Every piece of the explanation fell into place"),
         ("I kept mixing up what each line referred to", "I could distinguish the reference of every line"),
         ("The connections eluded me despite another reading", "A reading made the connections clear to me")),
    ),
    "confidence": (
        (("I trusted my own conclusion completely", "I had little faith in my own conclusion"),
         ("I felt sure that my judgment was sound", "I doubted whether my judgment was sound"),
         ("I was ready to stand behind my assessment", "I hesitated to stand behind my assessment")),
        (("I had no reservations about my decision", "I had many reservations about my decision"),
         ("I could defend my choice without hesitation", "I could barely bring myself to defend my choice"),
         ("I was convinced that my reading was right", "I was doubtful that my reading was right")),
        (("I would readily stake my reputation on my interpretation", "I would shrink from staking my reputation on my interpretation"),
         ("I backed my verdict without a second thought", "I could scarcely back my own verdict"),
         ("My assessment felt firmly grounded", "My assessment felt painfully shaky")),
    ),
    "uncertainty": (
        (("I could not tell which outcome would follow", "I could tell which outcome would follow"),
         ("Several possible results remained open to me", "Only one result remained possible to me"),
         ("I had no basis to choose between the possibilities", "I had a firm basis for choosing between the possibilities")),
        (("I could not narrow down the possible result", "The result was determined in advance"),
         ("More than one outcome still seemed plausible", "Every other outcome was ruled out"),
         ("The information left the future unresolved", "The information settled what would happen next")),
        (("The evidence left me unable to pick one forecast", "The evidence left me with one definite forecast"),
         ("I could assign plausible odds to incompatible alternatives", "The alternatives could be rejected outright"),
         ("What came next could still have gone either way", "What came next could have gone only one way")),
    ),
}


def build():
    rows = []
    for concept, variants in DESCRIPTIONS.items():
        for (split, topics), phrases in zip(TOPICS.items(), variants, strict=True):
            for (index, topic), (wording, alternatives) in product(enumerate(topics, 1), enumerate(phrases)):
                original = f"{concept}-{split}-{index}-{wording}"
                for label, description in enumerate(alternatives[::-1]):
                    text = f"I was keeping notes about {topic}. {description}. I wrote down what happened."
                    if concept in text.lower():
                        raise ValueError(f"Target word leaks in {original}")
                    rows.append({"original": original, "split": split, "topic": topic, "wording": wording, "concept": concept,
                                 "label": label, "prompt": text})
    return rows
