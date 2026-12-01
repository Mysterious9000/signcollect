"""
SignLearn - shared settings for DYNAMIC (moving) signs.

collect_dynamic.py, train_dynamic.py and quiz.py all import these so the
recorded sequences and the live sequences are built the exact same way.
Change them in ONE place, then re-record + re-train.

A dynamic sign is a short clip of SEQ_LEN snapshots, one every
1/SAMPLE_HZ seconds:   30 snapshots at 20 Hz  =  a 1.5 second window.
Sampling by TIME (not by camera frame) keeps training and the quiz
consistent even though the quiz runs slower than the recorder.
"""

SEQ_LEN = 30          # snapshots per sequence
SAMPLE_HZ = 20        # snapshots per second
MAX_HANDS = 2         # 2 hands x 21 landmarks x (x, y, z) = 126 values
FEATURES = MAX_HANDS * 21 * 3

DATA_DIR = "dynamic_data"     # dynamic_data/<label>/<timestamp>.npy
