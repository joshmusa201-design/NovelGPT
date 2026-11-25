import pandas as pd
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import math
import os 


train_1 = None
train_2 = None
validation = None

# Stream the actual story text from both training datasets
def story_iterator():
    for df in (train_1, train_2):
        for text in df["text"].dropna():
            yield str(text)

# loading the dataset
def initialize_training_data():
    global train_1, train_2, validation, tokenizer

    train_1 = pd.read_parquet('C:\\Users\\LENOVO\\Desktop\\Athen_ai\\train-00000-of-00004-2d5a1467fff1081b.parquet')
    train_2 = pd.read_parquet("C:\\Users\\LENOVO\\Desktop\\Athen_ai\\train-00001-of-00004-5852b56a2bd28fd9.parquet")
    validation = pd.read_parquet("C:\\Users\\LENOVO\\Desktop\\Athen_ai\\validation-00000-of-00001-869c898b519ad725.parquet")
 
    # Create a new BPE tokenizer
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"], vocab_size=50000)

        # Train the tokenizer
    tokenizer.train_from_iterator( story_iterator(), trainer=trainer, length=len(train_1) + len(train_2))


    # Save the trained tokenizer
    tokenizer.save( r"C:\Users\LENOVO\Desktop\Athen_ai\novelgpt_tokenizer.json")

    tokenizer = Tokenizer.from_file(r"C:\Users\LENOVO\Desktop\Athen_ai\novelgpt_tokenizer.json")
            

def training_iterator(sequence_length=256, max_stories=100):

    stories_seen = 0

    for df in (train_1, train_2):
        for story in df["text"].dropna():

            if stories_seen >= max_stories:
                return

            encoded = tokenizer.encode(str(story))
            token_ids = encoded.ids

            stories_seen += 1

            # Split each story into manageable sequences
            for start in range(0, len(token_ids) - 1, sequence_length):

                end = min(start + sequence_length + 1, len(token_ids))

                input_tokens = np.array(token_ids[start:end - 1])
                target_tokens = np.array(token_ids[start + 1:end])

                if len(input_tokens) == 0:
                    continue

                yield input_tokens, target_tokens
# Test it
#encoded = tokenizer.encode("the dog was killed by the youth of the community")
#token_id = np.array(encoded.ids)
#tokens = encoded.tokens
#target_ids= lambda x: x[1:]
#target = target_ids(token_id)

#generating the position for each token
#position = np.arange(len(token_id))

# retrieving the corresponding vectors
#token_vector = embeddings_layer[token_id]
#position_vector = position_embeddings[position]

#combinie tokens and positional information
#combine_embeddings = token_vector + position_vector

#print("tokens", tokens)
#print()
#print("token ids", token_id)
#print()
#print("token_vector", token_vector)
#print()
#print("position_vector", position_vector)
#print()
#print("embeddings", embeddings_layer)
#print()
#print("position layer", position_embeddings)
#print()
#print("combine_embeddings", combine_embeddings)

#print("Vocabulary size:", tokenizer.get_vocab_size())

class transformer:
    def __init__(self, d_model=64, num_heads=4):
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert d_model % num_heads == 0
        
        # Each head gets independent Q, K and V weights
        self.q_weights = [
            np.random.randn(d_model, self.head_dim) * 0.02
            for _ in range(num_heads)
        ]
        
        self.k_weights = [
            np.random.randn(d_model, self.head_dim) * 0.02
            for _ in range(num_heads)
        ]
        
        self.v_weights = [
            np.random.randn(d_model, self.head_dim) * 0.02
            for _ in range(num_heads)
        ]

        self.w_o = np.random.randn(d_model, d_model) * 0.02

        # feed forward layer weights
        self.W1 = np.random.randn(d_model, 256) * 0.02
        self.W2 = np.random.randn(256, d_model) * 0.02
        self.b1 = np.zeros(256)
        self.b2 = np.zeros(d_model)

        # Layer normalization parameters
        self.gamma1 = np.ones(d_model)
        self.beta1 = np.zeros(d_model)

        self.gamma2 = np.ones(d_model)
        self.beta2 = np.zeros(d_model)

# embedding layer has 64 dimension(row for each token) and 50,000 column which is the same number as the vocabulary size(token)
    def embeddings_position(self, token_ids):
        self.input_tokens = np.array(token_ids)

        self.position = np.arange(len(self.input_tokens))

        # retrieving the corresponding vectors
        token_vector = embeddings_layer[self.input_tokens]
        position_vector = position_embeddings[self.position]

        #combinie tokens and positional information
        self.combine_embeddings = token_vector + position_vector

        return self.combine_embeddings

    def layer_normalization(self, combine_embeddings, gamma, beta):
        mean = np.mean(combine_embeddings, axis=-1, keepdims=True)
        variance = np.var(combine_embeddings, axis=-1, keepdims=True)

        y = (combine_embeddings - mean) / np.sqrt(variance + 1e-8)

        normalized = y * gamma + beta
        return normalized, y, variance
    
    def attention_layer(self, q, k, v, combine_embeddings):
        query = combine_embeddings @ q
        key = combine_embeddings @ k
        value = combine_embeddings @ v

        self.query = query
        self.key = key
        self.value = value
        

        # TRANSPOSING K AND GETTING THE ATTENSION SCORE YH
        k_transpose = key.T  # np.transpose(key)
        attention_score = query @ k_transpose

        # scaling the attention score by the square root of head dimension to prevent large values which can lead to vanishing gradients during training
        
        scaled_scores = attention_score / np.sqrt(self.head_dim)

        #masking
        masking = np.triu(np.ones_like(scaled_scores), k=1)
        mask = np.where(masking, -np.inf, scaled_scores)

        # applying softmax
        exponent = np.exp(mask)
        softmax = exponent / np.sum(exponent, axis=1, keepdims=True)
        self.attention_weight = softmax
        #getting the attention weight/output i.e attention output = softmax(QK^T/ square root of the lenght of k transpose)@ V
        attention_output = softmax @ value
        self.attention_output = attention_output
        
        return attention_output
    
    def multi_head(self, normalized):
        head_output = []
        self.head_cache = []
        for i in range(self.num_heads):
             output = self.attention_layer(
                self.q_weights[i],
                self.k_weights[i],
                self.v_weights[i],
                normalized
                
            )
             head_output.append(output)
             self.head_cache.append({
                 "Q": self.query,
                 "K": self.key,
                 "V": self.value,
                 "A":  self.attention_weight})
        

        concatenated = np.concatenate(head_output, axis=1)

        self.concatenated = concatenated
        self.normalized_attention_input = normalized


        
        final_output = concatenated @ self.w_o
        return final_output
    
    def forward_pass(self, token_ids):
        combine_embeddings = self.embeddings_position(token_ids)

        # First LayerNorm
        normalized1, y, variance = self.layer_normalization(
            combine_embeddings, self.gamma1, self.beta1
        )

        self.y1 = y
        self.variance = variance

        # Multi-head attention
        multi_head_output = self.multi_head(normalized1)

        # First residual connection
        residual_output = combine_embeddings + multi_head_output

        # Second LayerNorm
        normalized2, y2, variance2 = self.layer_normalization(
            residual_output, self.gamma2, self.beta2
        )
        self.normalized2 = normalized2
        self.y2 = y2
        self.variance2 = variance2

        # FFN
        expanding = normalized2 @ self.W1 + self.b1
        self.expanding = expanding
        

        gelu = 0.5 * expanding * (
            1 + np.tanh(
                np.sqrt(2 / np.pi) *
                (expanding + 0.044715 * expanding**3)
            )
        )

        self.gelu = gelu

        returning_back_to_original = gelu @ self.W2 + self.b2

        # Second residual connection
        final_output = residual_output + returning_back_to_original
        return final_output

class Train():
    def __init__(self, learning_rate=0.001, epoch=100, batch_size=10,tokenizer_vocabulary=50000, model_dimension=64):
        self.d_model = model_dimension
        self.learning_rate = learning_rate
        self.epoch = epoch
        self.batch_size = batch_size
        self.tokenizer_vocabulary = tokenizer_vocabulary
        self.w_vocab = np.random.randn( self.d_model, self.tokenizer_vocabulary) * 0.02

    def logits(self, trans_output):
        vocabulary_score = trans_output @ self.w_vocab
        return vocabulary_score

    def softmax(self, logits):
        logits = logits - np.max(logits, axis=1, keepdims=True)

        exponent = np.exp(logits)
        softmax_output = exponent / np.sum(exponent, axis=1, keepdims=True)
        
        return softmax_output
    def cross_entropy_loss(self, softmax_output, target_tokens):
        correct_probabilities = softmax_output[
            np.arange(len(target_tokens)), target_tokens
        ]

        losses = -np.log(np.clip(correct_probabilities, 1e-12, 1.0))

        mean_loss = np.mean(losses)

        return mean_loss
     
    def next_token_prediction(self, trans_output, target_tokens):
        logits = self.logits(trans_output)
        softmax_output = self.softmax(logits)
        loss = self.cross_entropy_loss(softmax_output, target_tokens)
        return loss, softmax_output

    def vocab_backward(self, trans_output, softmax_output, target_tokens):
        N = len(target_tokens)
        # Create one-hot targets
        Y = np.zeros_like(softmax_output)
        Y[np.arange(N), target_tokens] = 1

        # Gradient of loss with respect to logits
        dZ = (softmax_output - Y) / N

        # Gradient of vocabulary weights
        dW_vocab = trans_output.T @ dZ

        # Gradient flowing back into Transformer
        dH = dZ @ self.w_vocab.T

        return dW_vocab, dH
    def ffn_backward_second_layer(self, transformer, gelu_output, dY):
        # Gradient for W2
        dW2 = gelu_output.T @ dY

    # Gradient for b2
        db2 = np.sum(dY, axis=0)

    # Gradient flowing back into GELU
        dG = dY @ transformer.W2.T

        return dG, db2, dW2

    def gelu_gradient(self, expanding, dG):
        tanh_input = np.sqrt(2 / np.pi) * (expanding + 0.044715 * expanding**3)
        tanh_output = np.tanh(tanh_input)
        gelu_derivative = (0.5 * (1 + tanh_output) + 0.5 * expanding * (1 - tanh_output**2)* np.sqrt(2 / np.pi) * (1 + 3 * 0.044715 * expanding**2))
        dA = dG * gelu_derivative
        return dA

    def ffn_backward_first_layer(self, normalise, dA):
        # gradient for w1
        dw1= normalise.T @ dA

        # gradient for b1
        db1 = np.sum(dA, axis=0)

        return dw1, db1

    def normalized_back_prop(self, dA, w1):
        dNormalized = dA @ w1.T
        return dNormalized

    def layernorm_parameters_backward(self, dNormalized, y):
        dgamma = np.sum(dNormalized * y, axis=0)
        dbeta = np.sum(dNormalized, axis=0)

        return dgamma, dbeta
    def layernorm_input_backward(self, dNormalized, y, gamma, variance, epsilon=1e-8):
        inv_std = 1 / np.sqrt(variance + epsilon)

        mean_dY = np.mean(dNormalized, axis=-1, keepdims=True)

        mean_dY_norm = np.mean(dNormalized * y, axis=-1, keepdims=True)

        dX = gamma * inv_std * ( dNormalized - mean_dY - y * mean_dY_norm)
        return dX

    def attention_head_backward(self,X, Q, K, V, A, dO, Wq, Wk, Wv, head_dim):
        # STEP 1: Backpropagate through O = A @ V
        # Gradient flowing into Vf
        
        dV = A.T @ dO

        # Gradient flowing into A
        dA = dO @ V.T
        
        # STEP 2: Backpropagate through softmax
        dS = A * ( dA - np.sum(dA * A, axis=1, keepdims=True))


        # STEP 3: Backpropagate through scaled dot-product attention

        scale = np.sqrt(head_dim)

        dQ = (dS @ K) / scale
        dK = (dS.T @ Q) / scale


        # STEP 4: Backpropagate through Q, K and V projections

        dWq = X.T @ dQ
        dWk = X.T @ dK
        dWv = X.T @ dV


        # STEP 5: Calculate gradient flowing into X

        dXq = dQ @ Wq.T
        dXk = dK @ Wk.T
        dXv = dV @ Wv.T

        dX = dXq + dXk + dXv
        
        return dWq, dWk, dWv, dX

    def multi_head_backward(self, transformer, dY):
        # Step 1: Output projection backward
        dW_o = transformer.concatenated.T @ dY

        dConcatenated = dY @ transformer.w_o.T

        # Step 2: Split gradient into four heads
        head_gradients = np.split( dConcatenated, transformer.num_heads, axis=1)

        # Store gradients for each head
        dWq_list = []
        dWk_list = []
        dWv_list = []

        # Gradient flowing back into the shared input
        dX_total = np.zeros_like(transformer.normalized_attention_input)
        # Step 3: Backpropagate through each head
        for i in range(transformer.num_heads):
            cache = transformer.head_cache[i]
            dWq, dWk, dWv, dX = self.attention_head_backward(transformer.normalized_attention_input, cache["Q"], cache["K"], cache["V"], cache["A"], head_gradients[i], transformer.q_weights[i], transformer.k_weights[i], transformer.v_weights[i], transformer.head_dim)

            dWq_list.append(dWq)
            dWk_list.append(dWk)
            dWv_list.append(dWv)

            # Add each head's input gradient
            dX_total += dX
            
        return dW_o, dWq_list, dWk_list, dWv_list, dX_total
    
    def first_layer_norm_back_propagation(self, transformer, dX_attention):
        dgamma1, dbeta1 = self.layernorm_parameters_backward(dX_attention, transformer.y1)

        dX_layernorm = self.layernorm_input_backward(dX_attention, transformer.y1, transformer.gamma1, transformer.variance)
        return dgamma1, dbeta1, dX_layernorm

    def second_layer_norm_back_propagation( self, transformer, dNormalized2):
        dgamma2, dbeta2 = self.layernorm_parameters_backward( dNormalized2, transformer.y2)

        dR_layernorm = self.layernorm_input_backward( dNormalized2, transformer.y2, transformer.gamma2, transformer.variance2)

        return dgamma2, dbeta2, dR_layernorm

    def embeddings_backward(self, transformer, dCombine_embeddings, embeddings_layer, position_embeddings):
        dEmbeddings = np.zeros_like(embeddings_layer)
        dPosition_embeddings = np.zeros_like(position_embeddings)
        np.add.at(dEmbeddings,transformer.input_tokens, dCombine_embeddings)

        np.add.at(dPosition_embeddings, transformer.position, dCombine_embeddings)
        return dEmbeddings, dPosition_embeddings

    def first_residual_backward(self, transformer, dR):
        # Direct residual branch
        dX_direct = dR

    # Multi-head attention backward
        dW_o, dWq_list, dWk_list, dWv_list, dX_attention = (self.multi_head_backward(transformer, dR))

        # LayerNorm 1 backward
        dgamma1, dbeta1, dX_layernorm = ( self.first_layer_norm_back_propagation(transformer, dX_attention))

        # Combine both residual branches
        dCombine_embeddings = dX_direct + dX_layernorm

        return (dW_o, dWq_list, dWk_list, dWv_list, dgamma1, dbeta1, dCombine_embeddings)

    
    def second_residual_backward(self, transformer, dFinal):
        # STEP 1: Direct residual branch
        dR_direct = dFinal

        # STEP 2: FFN second layer backward
        dG, db2, dW2 = self.ffn_backward_second_layer( transformer, transformer.gelu, dFinal)

        # STEP 3: GELU backward
        dA = self.gelu_gradient(transformer.expanding, dG)

        # STEP 4: FFN first layer backward
        dW1, db1 = self.ffn_backward_first_layer( transformer.normalized2, dA)

        # STEP 5: Gradient flowing into LayerNorm 2
        dNormalized2 = self.normalized_back_prop(dA, transformer.W1)

        # STEP 6: LayerNorm 2 backward 
        dgamma2, dbeta2, dR_layernorm = (self.second_layer_norm_back_propagation(transformer, dNormalized2))

        # STEP 7: Combine residual gradients
        dR = dR_direct + dR_layernorm

        return dW2, db2, dW1, db1, dgamma2, dbeta2, dR


    def backward_pass(self, transformer, trans_output, softmax_output, target_tokens, embeddings_layer, position_embeddings):

        # STEP 1: Vocabulary backward
        dW_vocab, dFinal = self.vocab_backward(trans_output, softmax_output, target_tokens)

        # STEP 2: Second residual backward
        (dW2, db2, dW1, db1, dgamma2, dbeta2, dR) = self.second_residual_backward(transformer, dFinal)

    # STEP 3: First residual backward
        (dW_o, dWq_list, dWk_list, dWv_list, dgamma1, dbeta1, dCombine_embeddings) = self.first_residual_backward(transformer, dR)

    # STEP 4: Embedding backward
        dEmbeddings, dPosition_embeddings = self.embeddings_backward(transformer, dCombine_embeddings, embeddings_layer, position_embeddings)

    # STEP 5: Collect all gradients
        gradients = {"w_vocab": dW_vocab, 
        "W1": dW1,
        "b1": db1,
        "W2": dW2,
        "b2": db2,

        "w_o": dW_o,
        "q_weights": dWq_list,
        "k_weights": dWk_list,
        "v_weights": dWv_list,

        "gamma1": dgamma1,
        "beta1": dbeta1,
        "gamma2": dgamma2,
        "beta2": dbeta2,

        "embeddings": dEmbeddings,
        "position_embeddings": dPosition_embeddings}

        return gradients

    def update_parameters(self, transformer, gradients, embeddings_layer, position_embeddings):
        
        lr = self.learning_rate

        # STEP 1: Update vocabulary weights
        self.w_vocab -= lr * gradients["w_vocab"]

        # STEP 2: Update FFN weights and biases
        transformer.W1 -= lr * gradients["W1"]
        transformer.b1 -= lr * gradients["b1"]

        transformer.W2 -= lr * gradients["W2"]
        transformer.b2 -= lr * gradients["b2"]

        # STEP 3: Update attention output projection
        transformer.w_o -= lr * gradients["w_o"]

        # STEP 4: Update Q, K and V weights for every head
        for i in range(transformer.num_heads):
            transformer.q_weights[i] -= lr * gradients["q_weights"][i]

            transformer.k_weights[i] -= lr * gradients["k_weights"][i]

            transformer.v_weights[i] -= lr * gradients["v_weights"][i]

        # STEP 5: Update LayerNorm parameters
        transformer.gamma1 -= lr * gradients["gamma1"]
        transformer.beta1 -= lr * gradients["beta1"]

        transformer.gamma2 -= lr * gradients["gamma2"]
        transformer.beta2 -= lr * gradients["beta2"]

        # STEP 6: Update token embeddings
        embeddings_layer -= lr * gradients["embeddings"]

        # STEP 7: Update positional embeddings
        position_embeddings -= lr * gradients["position_embeddings"]

        return embeddings_layer, position_embeddings


# SAVING THE DATA/UPDATED WEIGHT



CHECKPOINT_PATH = "novelgpt_v1_checkpoint.npz"


def save_checkpoint(
    transformer_model,
    training,
    embeddings_layer,
    position_embeddings,
    epoch,
    sequence_count
):

    checkpoint = {
        "w_vocab": training.w_vocab,

        "w_o": transformer_model.w_o,

        "W1": transformer_model.W1,
        "W2": transformer_model.W2,
        "b1": transformer_model.b1,
        "b2": transformer_model.b2,

        "gamma1": transformer_model.gamma1,
        "beta1": transformer_model.beta1,
        "gamma2": transformer_model.gamma2,
        "beta2": transformer_model.beta2,

        "embeddings_layer": embeddings_layer,
        "position_embeddings": position_embeddings,

        "epoch": np.array(epoch),
        "sequence_count": np.array(sequence_count)
    }

    # Save all attention heads
    for i in range(transformer_model.num_heads):

        checkpoint[f"q_{i}"] = transformer_model.q_weights[i]
        checkpoint[f"k_{i}"] = transformer_model.k_weights[i]
        checkpoint[f"v_{i}"] = transformer_model.v_weights[i]

    # Save to a temporary file first
    temp_path = CHECKPOINT_PATH + ".tmp.npz"

    np.savez_compressed(temp_path, **checkpoint)

    # Replace the previous checkpoint
    os.replace(temp_path, CHECKPOINT_PATH)

    print(
        f"Checkpoint saved | "
        f"Epoch: {epoch} | "
        f"Sequences: {sequence_count}"
    )



def load_checkpoint(transformer_model, training):

    global embeddings_layer, position_embeddings

    if not os.path.exists(CHECKPOINT_PATH):
        print("No checkpoint found. Starting from scratch.")

        return None, None, 0, 0

    data = np.load(CHECKPOINT_PATH)

    training.w_vocab = data["w_vocab"].copy()

    transformer_model.w_o = data["w_o"].copy()

    transformer_model.W1 = data["W1"].copy()
    transformer_model.W2 = data["W2"].copy()
    transformer_model.b1 = data["b1"].copy()
    transformer_model.b2 = data["b2"].copy()

    transformer_model.gamma1 = data["gamma1"].copy()
    transformer_model.beta1 = data["beta1"].copy()
    transformer_model.gamma2 = data["gamma2"].copy()
    transformer_model.beta2 = data["beta2"].copy()

    # Restore all attention heads
    for i in range(transformer_model.num_heads):

        transformer_model.q_weights[i] = data[f"q_{i}"].copy()
        transformer_model.k_weights[i] = data[f"k_{i}"].copy()
        transformer_model.v_weights[i] = data[f"v_{i}"].copy()

    embeddings_layer = data["embeddings_layer"].copy()
    position_embeddings = data["position_embeddings"].copy()

    epoch = int(data["epoch"])
    sequence_count = int(data["sequence_count"])

    data.close()

    print(f"Checkpoint loaded | Epoch: {epoch}")

    return embeddings_layer, position_embeddings, epoch, sequence_count


# GENERATED TEXT


def generate_text(
    transformer_model,
    training,
    tokenizer,
    prompt,
    max_new_tokens=50
):

    # Convert the prompt into token IDs
    encoded = tokenizer.encode(prompt)
    token_ids = encoded.ids

    if not token_ids:
        raise ValueError("Prompt cannot be empty.")

    # Generate tokens one at a time
    for _ in range(max_new_tokens):

        # Respect the model's maximum context length
        input_ids = np.array(token_ids[-256:])

        # Forward pass
        trans_output = transformer_model.forward_pass(input_ids)

        # Get vocabulary scores
        logits = training.logits(trans_output)

        # Use the final position to predict the next token
        next_token_logits = logits[-1]

        # Convert scores into probabilities
        next_token_logits -= np.max(next_token_logits)

        probabilities = np.exp(next_token_logits)
        probabilities /= np.sum(probabilities)

        # Select the most probable token
        next_token = int(np.argmax(probabilities))

        # Append prediction to the sequence
        token_ids.append(next_token)

    # Convert generated token IDs back into text
    generated_text = tokenizer.decode(token_ids)

    return generated_text


if __name__ == "__main__":
    initialize_training_data()
    transformer_model = transformer()
    training = Train(learning_rate=0.05, epoch=400)

       # Restore the previous model
    loaded = load_checkpoint(transformer_model, training)

    embeddings_layer, position_embeddings, start_epoch, sequence_count = loaded

    if embeddings_layer is None:
        raise RuntimeError("No trained checkpoint found!")

    print("Checkpoint restored!")
    print("Starting from epoch:", start_epoch)


    num_epochs = 400

    for epoch in range(start_epoch, num_epochs):

        total_loss = 0
        sequence_count = 0

        for input_tokens, target_tokens in training_iterator(
            sequence_length=256,
            max_stories=100
        ):

            # Forward pass
            trans_output = transformer_model.forward_pass(input_tokens)

            # Calculate loss
            loss, softmax_output = training.next_token_prediction(
                trans_output, target_tokens
            )

            
            predicted_tokens = np.argmax(softmax_output, axis=1)

            # Backward pass
            gradients = training.backward_pass(
                transformer_model,
                trans_output,
                softmax_output,
                target_tokens,
                embeddings_layer,
                position_embeddings
            )

            # Update parameters
            embeddings_layer, position_embeddings = training.update_parameters(
                transformer_model,
                gradients,
                embeddings_layer,
                position_embeddings
            )

            total_loss += loss
            sequence_count += 1

            if sequence_count % 50 == 0:
                print(
                    f"Epoch {epoch + 1} | "
                    f"Sequences: {sequence_count} |"
                    f"Loss: {loss:.6f}"
                )
                print("PREDICTED:", tokenizer.decode(predicted_tokens[:20]))
                print("EXPECTED:", tokenizer.decode(target_tokens[:20]))
                
                save_checkpoint( transformer_model, training, embeddings_layer, position_embeddings, epoch, sequence_count)


        if sequence_count > 0:
            average_loss = total_loss / sequence_count
            print(
                f"Epoch {epoch + 1} completed | "
                f"Average Loss: {average_loss:.6f}"
            )

            save_checkpoint(transformer_model, training, embeddings_layer, position_embeddings, epoch + 1, 0)

    print("Training finished!")




    
