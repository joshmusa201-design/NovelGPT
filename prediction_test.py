
from model import transformer, Train, load_checkpoint, generate_text
from tokenizers import Tokenizer

# Load your trained tokenizer
tokenizer = Tokenizer.from_file("novelgpt_tokenizer.json")

# Create model objects
transformer_model = transformer()
training = Train()

# Restore trained parameters
loaded = load_checkpoint(transformer_model, training)

if loaded[0] is None:
    raise RuntimeError("No complete trained checkpoint found.")

embeddings_layer, position_embeddings, epoch, sequence_count = loaded

print("Model restored successfully!")
print("Checkpoint epoch:", epoch)

# Generate text
prompt = "who is joe"
#"Once upon a time, there was a little boy named"

result = generate_text(
    transformer_model,
    training,
    tokenizer,
    prompt,
    max_new_tokens=50
)

print("\nGenerated text:")
print(result)

