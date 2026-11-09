"""Source-specific findings verified in the archived GLARE decoder inspections.

Hashes identify complete original videos, never participant names alone.
Unrecognised sources still undergo the ordinary strict frame-count checks.
"""

# Job 1148208: final JPEG samples are present but excluded by MP4 edit lists.
terminalEditListSources = {
    "f76c7ddfcb8535317531b8b102aa2a16a741321999b77d9abf1c736d3875f88a",
    "9733594422790ab73a154a2a2dfb9222d35e0e6e2ff7a83342bfe4f76473e42a",
}

# Job 1147298: damaged JPEG packets confirmed independently of model inference.
corruptFrames = {
    "9b68806c9d5093f7959d642813cb3ad79af1eeffac44f9c522929bc9ddcd81fe":
        (20648, 34295, 37924, 47793, 54876, 66063),
    "73589113742fe3c43af25e4d53133c41c7556f8331f3e4881f8e0e10cbc7bf1e":
        (39020, 208612, 288493, 334624),
    # Job 1148507: exact original-packet warnings, matched by native timestamp.
    "47c326f069d798a7d08b914a778903688d37eafb9e9e19b9570dfd010a5ee892":
        (9798, 140412),
    "f76c7ddfcb8535317531b8b102aa2a16a741321999b77d9abf1c736d3875f88a":
        (10791, 11774, 18626, 43373, 63877, 118347, 145360, 291973, 337991),
    "cbed18a09ea06b4fa7e48b9ec13f0800e4240dc4b21dd3ea454b06e1d93a38da":
        (6730,),
    "f10cce04b496a50fe6285443e8b5af73b44225bdd126977e55ddc69fa5a52f63":
        (9739, 23945, 84246, 138963),
}
