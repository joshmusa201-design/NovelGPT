import numpy as np
you  = np.random.randn(5, 10)
target_tokens = np.array([1, 2, 4, 5, 6])
Y = np.zeros_like(you)
N = len(target_tokens)
        # Create one-hot targets
Y[np.arange(N), target_tokens] = target_tokens
print("bro NNAMDI", you - Y)
Y[np.arange(N), target_tokens] = 1
print("Y", Y)
print("you", you)
dZ = (you - Y) /N
print("inamdi azikwe")
print(dZ)
print()
