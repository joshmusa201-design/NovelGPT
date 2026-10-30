import numpy as np

first_one = np.random.rand(5, 10)
second_one = np.random.rand(10, 10)

combination = first_one @ second_one
masking = np.tril(combination)
them = np.where(masking == 1)
#mask = np.trill(combination, -1)
print("masking", them[0][0])
print()
print("cobination", masking)

#print("masking", mask)
