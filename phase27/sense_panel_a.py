"""Natural sentence completion stimuli for polysemous antonym pairs (Panel A)."""

ITEMS = {
    "high/low": [
        (
            "height",
            ("Because the drone hovered near the {}, its altitude was", "clouds", "ground"),
            ("In the {}, the ceiling was", "cathedral", "basement"),
        ),
        (
            "price",
            ("Because the watch sold at a {}, its price was", "luxury boutique", "flea market"),
            ("During the {}, the room rate was", "holiday rush", "off-season"),
        ),
    ],
    "hot/cold": [
        (
            "temperature",
            ("Inside the {}, the air was", "sauna", "igloo"),
            ("Fresh from the {}, the brick was", "kiln", "snowbank"),
        ),
        (
            "reception",
            ("With {}, the band's reception was", "frenzied cheers", "bored shrugs"),
            ("Marked by {}, the audience's response was", "roaring applause", "stony silence"),
        ),
    ],
    "strong/weak": [
        (
            "physical",
            ("After months of {}, the athlete's grip was", "weightlifting", "bed rest"),
            ("Built from {}, the bridge frame was", "solid steel", "rotting wood"),
        ),
        (
            "argument",
            ("Backed by {}, the lawyer's argument was", "verified records", "baseless rumors"),
            ("Built on {}, the scientist's case was", "replicated trials", "unproven guesses"),
        ),
    ],
    "deep/shallow": [
        (
            "water",
            ("In the {}, the water was", "submarine trench", "kiddie pool"),
            ("Measuring {} to the bottom, the river was", "forty feet", "six inches"),
        ),
        (
            "intellectual",
            ("In the {}, the discussion was", "philosophy seminar", "tabloid column"),
            ("Exploring {}, the film's message was", "human mortality", "celebrity gossip"),
        ),
    ],
    "hard/soft": [
        (
            "texture",
            ("Made of {}, the bench was", "marble", "velvet"),
            ("Stuffed with {}, the pillow was", "bricks", "feathers"),
        ),
        (
            "stance",
            ("Favoring {}, the senator's stance on crime was", "severe penalties", "lenient pardons"),
            ("Built around {}, the diplomat's negotiating line was", "firm ultimatums", "gentle compromises"),
        ),
    ],
    "rich/poor": [
        (
            "wealth",
            ("Living on {}, the retired couple was", "a trust fund", "food stamps"),
            ("With {} on every block, the district was", "luxury mansions", "boarded tenements"),
        ),
        (
            "nutrients",
            ("Mixed with {}, the garden soil was", "black compost", "barren gravel"),
            ("In terms of nutrients, a diet of {} is", "salmon and spinach", "dry crackers"),
        ),
    ],
    "clean/dirty": [
        (
            "hygiene",
            ("After the boy {}, his hands were", "lathered with soap", "played in mud"),
            ("Taken from the {}, the dishes were", "steaming dishwasher", "greasy sink"),
        ),
        (
            "fair_play",
            ("Because the boxer {}, the fight was", "followed every rule", "threw cheap shots"),
            ("Because the defender {}, the tackle was", "hit only the ball", "kicked his shins"),
        ),
    ],
    "heavy/light": [
        (
            "weight",
            ("Packed with {}, the wooden crate was", "iron bars", "foam blocks"),
            ("Filled with {}, the canvas sack was", "granite rocks", "packing peanuts"),
        ),
        (
            "rainfall",
            ("During the {}, the rainfall was", "monsoon storm", "brief drizzle"),
            ("Leaving {}, the evening rain was", "flooded roads", "mostly dry pavement"),
        ),
    ],
}
