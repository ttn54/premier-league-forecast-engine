import numpy as np
import pandas as pd

def simulate_match(probabilities):
    return np.random.choice(
        ["H", "D", "A"],
        p=probabilities
    )

result = simulate_match([0.5, 0.2, 0.3])
print(result)