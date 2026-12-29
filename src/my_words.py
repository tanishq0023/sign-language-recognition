"""Your personal word-sign vocabulary: everyday ASL words, how to sign them, and matching Kaggle signs.

(label shown/spoken, short how-to hint, name in the Kaggle asl-signs data or None)
Kaggle clips of the same sign are mixed into training as extra examples from other signers.
Edit this list to add or remove words, then record and retrain.
"""

WORDS = [
    # courtesy
    ("hello",     "flat hand at forehead, salute outward",            "hello"),
    ("bye",       "open hand, wave (bend fingers down/up)",          "bye"),
    ("please",    "flat hand on chest, rub in a circle",             "please"),
    ("thank you", "fingertips at chin, move hand forward/down",      "thankyou"),
    ("sorry",     "fist on chest, rub in a circle",                  None),
    # answers
    ("yes",       "fist nods up and down like a head",               "yes"),
    ("no",        "index+middle fingers snap onto thumb",            "no"),
    # people
    ("me",        "point index finger at your chest",                None),
    ("you",       "point index finger at the camera",                None),
    # questions
    ("what",      "both hands open, palms up, small shake",          None),
    ("where",     "index finger up, wag side to side",               "where"),
    ("why",       "fingertips touch forehead, pull out into Y-hand", "why"),
    # needs
    ("help",      "thumbs-up fist on flat palm, lift both up",       None),
    ("want",      "both clawed hands palms up, pull toward you",     None),
    ("eat",       "bunched fingertips tap your mouth",               "food"),
    ("drink",     "C-hand tips to mouth like a cup",                 "drink"),
    ("water",     "W-hand (3 fingers) taps chin",                    "water"),
    ("more",      "both bunched hands tap fingertips together",      None),
    ("finish",    "both open hands palms in, flip outward",          "finish"),
    ("bathroom",  "T-hand (thumb between fingers), shake sideways",  "potty"),
    # feelings
    ("good",      "flat hand from chin down onto other palm",        None),
    ("bad",       "flat hand from chin, flip down and away",         "bad"),
    ("happy",     "flat hand brushes up chest, twice",               "happy"),
    ("sad",       "open hands in front of face, move down",          "sad"),
    ("love",      "cross both fists over your chest",                None),
    ("name",      "two-finger H-hands tap together twice",           None),
]

OTHER = "_other"     # extra class: any other movement (from Kaggle's other signs), never typed


def labels():
    return [w for w, _, _ in WORDS]


def hint(label):
    return next((h for w, h, _ in WORDS if w == label), "")
