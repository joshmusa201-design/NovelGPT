from model import transformer

processing = transformer()
transformer_output = processing.forward_pass()
print("Transformer output:", transformer_output)
