import numpy as np
you = np.random.randn(10, 5)
them = np.random.randn(2, 3, 6)
print("you", you)

add = np.sum(you,axis=1, keepdims=True)
subtract = np.sum(you, axis=-1, keepdims=True)

print("add", add)
print()
print(subtract)

print("them",them)
kind = np.sum(them, axis=1, keepdims=True)
worst = np.sum(them, axis=-1, keepdims=True)

print("kind axis =1", kind)
print("worst axis =-1", worst)