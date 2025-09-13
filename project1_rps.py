# project1_rps
import random

def player(prev_play, opponent_history=[]):
    opponent_history.append(prev_play)

    def counter(move):
        if move == "R": return "P"
        if move == "P": return "S"
        if move == "S": return "R"

    if prev_play == "":
        return random.choice(["R", "P", "S"])

    # Simple frequency strategy
    freq = {"R": opponent_history.count("R"),
            "P": opponent_history.count("P"),
            "S": opponent_history.count("S")}
    likely = max(freq, key=freq.get)
    return counter(likely)
