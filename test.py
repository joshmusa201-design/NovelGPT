from model import transformer
from model import Train
import matplotlib.pyplot as plt
import numpy as np
processing = transformer()
training = Train()
transformer_output = processing.forward_pass()
print("Transformer output:", transformer_output)
training_output = training.next_token_prediction()
print("Training output:", training_output)




