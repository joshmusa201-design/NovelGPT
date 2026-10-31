import numpy as np

peace = np.random.randn(2, 5)
fools = np.random.randn(5, 4)
combination = peace @ fools

print("peace", peace)

print()
print("FOOLS", fools)
print()
print("combination", combination)