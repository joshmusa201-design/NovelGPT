import pandas as pd
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import math

# loading the dataset
train_1 = pd.read_parquet('C:\\Users\\LENOVO\\Desktop\\Athen_ai\\train-00000-of-00004-2d5a1467fff1081b.parquet')
train_2 = pd.read_parquet("C:\\Users\\LENOVO\\Desktop\\Athen_ai\\train-00001-of-00004-5852b56a2bd28fd9.parquet")
validation = pd.read_parquet("C:\\Users\\LENOVO\\Desktop\\Athen_ai\\validation-00000-of-00001-869c898b519ad725.parquet")

print(validation["text"][0])
embeddings_layer = np.random.rand(50000, 64) 
position_embeddings = np.random.rand(256, 64)
weight_query = np.random.randn(64, 32) * 0.02
weight_key = np.random.randn(64, 32) * 0.02
weight_value = np.random.randn(64, 32)* 0.02


print(weight_query)
print()
print(weight_key)


# Create a new BPE tokenizer
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(special_tokens=["[UNK]", "[CLS]", "[SEP]", "[PAD]", "[MASK]"], vocab_size=50000)

# Stream the actual story text from both training datasets
def story_iterator():
    for df in (train_1, train_2):
        for text in df["text"].dropna():
            yield str(text)
            
# Train the tokenizer
tokenizer.train_from_iterator( story_iterator(), trainer=trainer, length=len(train_1) + len(train_2))


# Save the trained tokenizer
tokenizer.save( r"C:\Users\LENOVO\Desktop\Athen_ai\novelgpt_tokenizer.json")



tokenizer = Tokenizer.from_file(r"C:\Users\LENOVO\Desktop\Athen_ai\novelgpt_tokenizer.json")

# Test it
encoded = tokenizer.encode("she just want the best for her family and she will do anything to make sure they are safe and happy")
token_id = np.array(encoded.ids)
tokens = encoded.tokens
target_ids= lambda x: x[1:]
target = target_ids(token_id)

#generating the position for each token
position = np.arange(len(token_id))

# retrieving the corresponding vectors
token_vector = embeddings_layer[token_id]
position_vector = position_embeddings[position]

#combinie tokens and positional information
combine_embeddings = token_vector + position_vector

print("tokens", tokens)
print()
print("token ids", token_id)
print()
print("token_vector", token_vector)
print()
print("position_vector", position_vector)
print()
print("embeddings", embeddings_layer)
print()
print("position layer", position_embeddings)
print()
print("combine_embeddings", combine_embeddings)

print("Vocabulary size:", tokenizer.get_vocab_size())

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
    def embeddings_position(self):
        token_id = np.array(encoded.ids)
        self.input_tokens = token_id[:-1]

        
        target = token_id[1:]

        #generating the position for each token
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
    
    def forward_pass(self):
        combine_embeddings = self.embeddings_position()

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

print("TARGET", target)
processing = transformer()
trans_output = processing.forward_pass()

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
training = Train()
processing = transformer()

if __name__ == "__main__":

    processing = transformer()
    training = Train()

    # Forward pass
    trans_output = processing.forward_pass()

    # Calculate loss and probabilities
    loss, softmax_output = training.next_token_prediction(
        trans_output,
        target
    )

    # Backward pass
    gradients = training.backward_pass(
        processing,
        trans_output,
        softmax_output,
        target,
        embeddings_layer,
        position_embeddings
    )

    print("Loss:", loss)
    print("Backward pass completed.")







    
