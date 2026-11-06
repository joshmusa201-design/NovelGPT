from model import transformer
import matplotlib.pyplot as plt
processing = transformer()
transformer_output = processing.forward_pass()
print("Transformer output:", transformer_output)

plt.plot(transformer_output)
plt.xlabel("Token Position")
plt.ylabel("Output Value")
plt.title("Transformer Output")
plt.show()


