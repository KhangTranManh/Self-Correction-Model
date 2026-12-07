"""Source situations for the two-clause rule test."""


PAIRS = (
    ("wet", "dry"), ("open", "closed"), ("hot", "cold"), ("on", "off"),
    ("full", "empty"), ("light", "dark"), ("awake", "asleep"), ("loud", "quiet"),
)

# Each familiar case gives the subject and the observations associated with the first and second answer.
FAMILIAR = (
    (
        ("ground", "it rains", "it does not rain"),
        ("sponge", "water soaks into the sponge", "the sponge stays away from water"),
        ("grass", "the sprinkler sprays the grass", "the sprinkler does not spray the grass"),
        ("towel", "the towel falls into the bath", "the towel stays outside the bath"),
        ("sand", "a wave washes over the sand", "no waves reach the sand"),
    ),
    (
        ("gate", "the keeper swings the gate aside", "the keeper leaves the gate latched"),
        ("window", "the tenant lifts the window", "the tenant lowers and latches the window"),
        ("box", "the owner lifts the lid", "the owner presses the lid shut"),
        ("umbrella", "the walker spreads out the ribs", "the walker folds up the ribs"),
        ("drawer", "the clerk pulls the drawer out", "the clerk pushes the drawer in"),
    ),
    (
        ("water", "a stove heats the water nearly to boiling", "ice chills the water"),
        ("oven", "the burner heats the oven for an hour", "the oven stays in a freezing room overnight"),
        ("soup", "a cook heats the soup until it steams", "the soup sits in a refrigerator overnight"),
        ("stone", "the sun heats the stone all afternoon", "the stone lies buried in snow all afternoon"),
        ("pan", "a flame heats the pan", "the pan stays in a freezer"),
    ),
    (
        ("lamp", "the circuit supplies power to the lamp", "the circuit supplies no power to the lamp"),
        ("monitor", "the monitor receives power and starts", "the monitor loses all power"),
        ("fan", "the motor starts spinning", "the motor stops receiving power"),
        ("radio", "the radio starts playing a station", "the battery is disconnected from the radio"),
        ("projector", "the projector starts displaying an image", "the projector receives no power"),
    ),
    (
        ("bucket", "water reaches the rim", "all the water drains away"),
        ("tank", "fuel reaches the top mark", "the last drop of fuel drains away"),
        ("bag", "apples fill the bag to the brim", "every apple is taken out of the bag"),
        ("jar", "jam reaches the rim", "all the jam is scraped out"),
        ("basket", "laundry reaches the top of the basket", "every garment is taken out of the basket"),
    ),
    (
        ("room", "sunshine floods the room", "the blackout curtains block the only window"),
        ("sky", "the sun is high above the horizon", "the sun is far below the horizon at midnight"),
        ("hall", "the lamps illuminate the hall", "all the lamps lose power"),
        ("stage", "the spotlight illuminates the whole stage", "all the lights go out"),
        ("cellar", "a bright lamp illuminates the cellar", "the only lamp loses power"),
    ),
    (
        ("child", "the child wakes up and talks", "the child dozes and begins snoring"),
        ("guard", "the guard wakes and starts walking", "the guard falls into a deep sleep"),
        ("patient", "the patient wakes and answers questions", "the patient drifts into sleep"),
        ("cat", "the cat wakes and starts prowling", "the cat curls up and falls into sleep"),
        ("passenger", "the passenger wakes and reads", "the passenger dozes throughout the ride"),
    ),
    (
        ("radio", "the volume is turned to maximum", "the volume is turned almost all the way down"),
        ("music", "the band plays through amplifiers at maximum volume", "the band plays barely above a whisper"),
        ("room", "a band rehearses at maximum volume", "the band leaves and everyone whispers"),
        ("speaker", "the amplifier supplies maximum volume", "the amplifier supplies barely audible volume"),
        ("crowd", "everyone shouts together", "everyone whispers to their neighbor"),
    ),
)


SIGNALS = (
    ("the bell rings", "the bell does not ring"),
    ("the beacon flashes", "the beacon does not flash"),
    ("a triangle appears", "a triangle does not appear"),
    ("the clerk raises a flag", "the clerk does not raise a flag"),
    ("the clock chimes", "the clock does not chime"),
    ("the marker moves", "the marker does not move"),
    ("the visitor knocks", "the visitor does not knock"),
    ("the register records a mark", "the register does not record a mark"),
    ("the strip changes color", "the strip does not change color"),
    ("the contest begins", "the contest does not begin"),
    ("the attendant claps", "the attendant does not clap"),
    ("the blue card appears", "the blue card does not appear"),
    ("the counter advances", "the counter does not advance"),
    ("the signal pulses", "the signal does not pulse"),
    ("the colored disk rotates", "the colored disk does not rotate"),
    ("the token falls", "the token does not fall"),
)


NEUTRAL_SUBJECTS = (
    ("sample", "fountain", "shaded stone", "cotton pad", "garden path", "practice cloth", "tray", "plot"),
    ("gate", "hatch", "latch", "visitor entrance", "screen door", "cabinet", "panel", "passage"),
    ("chamber", "metal plate", "test bath", "reservoir", "bench", "container", "staging room", "workshop"),
    ("printer", "lamp", "display", "pump", "terminal", "alarm", "receiver", "motor"),
    ("bin", "basin", "tank", "silo", "jar", "drawer", "basket", "tray"),
    ("theater", "room", "hallway", "stage", "studio", "chamber", "passage", "courtyard"),
    ("sentinel", "actor", "cat", "visitor", "child", "patient", "passenger", "resident"),
    ("recording", "band", "machine", "station", "street", "radio", "siren", "workshop"),
)


DEMO_SUBJECTS = ("test cloth", "service hatch", "test plate", "service monitor",
                 "sample vessel", "observation booth", "test animal", "test speaker")
