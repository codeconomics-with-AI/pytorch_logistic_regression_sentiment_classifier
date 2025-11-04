import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import datasets
import numpy as np
import nltk
from nltk.corpus import stopwords
from collections import Counter
import re
import string
from datasets import DatasetDict
import multiprocessing as mp

def preprocess_text(batch, stopwords):
    """
    Function for example's text preprocessing due to strip HTML, lowercase, remove punctuation, remove stopwords,
    remove single-character alphabetic tokens
    Args:
        batch: dictionary containing a 'text' field (batched samples)
        stopwords: list of stopwords like "the", "is", etc

    Returns:
        Dictionary with the processed text as 'words'
    """
    # List of raw texts from the current batch
    texts = batch["text"]
    # Initialize list to accumulate tokenized and cleaned texts
    out_words = []
    # Define variable for further drop punctuation except underscore
    punct_without_underscore = string.punctuation.replace("_", "")

    # Process each review (text) independently
    for text in texts:

        # Replace all HTML tags with a space
        # r'': define a raw string so backslashes (like \n, \d) are not treated as escape characters by Python
        # <.*?>: finds the shortest string that starts with < and ends with >, what allows works tag by tag, even if there are many tags
        text = re.sub(r'<.*?>', ' ', text)
    
        # Convert all text to lowercase
        text = text.lower()
    
        # Expand contractions from n't to not
        text = re.sub(r"n['’]t\b", " not", text)
        # Join negation with next token (from "not good" to "not_good") to preserve its meaning 
        text = re.sub(r"\bnot\s+([a-z]+)\b", r"not_\1", text)
    
        # Remove all punctuation from the string text except underscore 
        # str.maketrans(): create a translation table
        # translate(): use translation table to remove all punctuation except underscore from the string text
        text = text.translate(str.maketrans('', '', punct_without_underscore))
    
        # Split the cleaned string into a list of words (tokens), using space as the default delimiter
        words = text.split()
    
        # Remove stopwords (like "the", "is", "and") that don’t carry meaningful sentiment
        words = [word for word in words if word not in stopwords]
    
        # Remove single-character alphabetic words
        words = [word for word in words if not (len(word) == 1 and word.isalpha())]

        # Append processed tokens for this example
        out_words.append(words)

    return {'words': out_words}

def build_vocab(dataset, k=10000):
    """
    Build a vocabulary of the k most frequent words

    Args:
      dataset: dataset containing tokenized texts
      k: number of most frequent words to keep

    Returns:
      word_to_id: dictionary mapping words to ids
      id_to_word: dictionary mapping ids to words
     """
    
    # Initializes an empty Counter object to store how many times each word appears in the dataset
    freq = Counter()
    
    # Loops over every example (row) in the dataset
    # example['words']: list of cleaned words
    # freq.update(...): adds the word counts from each list to the total frequency count
    for example in dataset:
        freq.update(example['words'])

    # Extract the top k most frequent words from the freq Counter
    most_common = freq.most_common(k)

    # Build a dictionary word_to_id to map each word to a unique number
    # Build word_to_id starting with index 0 for padding and index 1 for unknown words 
    word_to_id = {'<PAD>': 0, '<UNK>': 1}
    # Loop over the list of the top k most common words words sorted by frequency
    # idx: words indices, which start from 2 because 0 is already used for <PAD> and 1 is already used for <UKN>
    # word: actual word from the vocabulary
    # freq: word’s frequency
    for idx, (word, freq) in enumerate(most_common, start=2):
        word_to_id[word] = idx

    # Create the reverse dictionary where indices will be keys and words will be their values 
    id_to_word = {idx: word for word, idx in word_to_id.items()}

    return word_to_id, id_to_word, freq

def add_ids(batch, word_to_id, max_len=250):
    """
    Convert words to ids. Cut sentences off at `max_len` or
    fill short sentences up to `max_len`, using `<PAD>`.
    Use the feature `attention_ids` to indicate whether an id
    is filled up or not.

    Args:
      batch: dicionarty containg 'words' (batched samples)
      word_to_id: dictionary mapping words to ids
      max_len: maximum length of a sentence of ids

    Returns:
      Dictionary with 'ids' and `attention_ids`
    """
    # List to hold token ids for each example in batch
    ids_batch = []
    # List to hold attention masks for each example in batch, where 1 represents real tokens and 0 represents paddingtokens
    atts_batch = []

    # Process each token sequence (review) in the batch
    for words in batch["words"]:
       # Map tokens to ids according from word_to_id. <UNK> index is used if some word is not presented in dictionary  
       example_ids = [word_to_id.get(word, word_to_id['<UNK>']) for word in words[:max_len]]
       # Define amount of real token in examples's attention ids, which will be represented with value 1
       example_atts = [1] * len(example_ids)
       # Compute amount of padding tokens for current example. it is larger then 0 if example's sequence is shorter than max_len
       example_pad_len = max_len - len(example_ids)
       # If sequence is shorter than max_len
       if example_pad_len > 0:
           # Append pad ids to current sequence, so its length will be equal max_len
           example_ids.extend([word_to_id['<PAD>']] * example_pad_len)
           # Append example's attention ids with 0 for padding tokens
           example_atts.extend([0] * example_pad_len)
       # Add example's final ids sequence to batch list
       ids_batch.append(example_ids)
       # Add example's final attention_ids to batch list
       atts_batch.append(example_atts)

    return {"ids": ids_batch, "attention_ids": atts_batch}

class MyDataset(Dataset):
    # Initialize the dataset for sentiment classification
    # inputs: sequence of token ids lists
    # attn: sequence of attention mask lists
    # targets: sequence of sentiment classification labels
    def __init__(self, inputs, attn, targets):
        # Call base class constructor
        super(MyDataset, self).__init__() 
        # Check whether inputs and target labels match in length
        assert len(inputs) == len(targets)
        # Store input features, attention_ids and target labels
        self.inputs = inputs
        self.attn = attn
        self.targets = targets

    # Return number of samples in the dataset
    def __len__(self):
        return len(self.inputs)

    # Return a single sample input features, attention_ids and target labels at the given index as a tuple (ids, attention_mask, label)
    def __getitem__(self, index):
        return self.inputs[index],self.attn[index], self.targets[index]
  
class LogReg(nn.Module):
  """
    Logistic Regression model with word embeddings for text classification.
    Model takes batch of token ids and their attention masks to map each token id into a dense vector using nn.Embedding.
    It zero outs embeddings corresponding to PAD tokens and averages the valid token embeddings to form one sentence vector to
    apply a linear layer for prediction a single logit per sentence.

    Args:
        emb_size: dimension of each embedding vector.
        vocab_size: number of tokens in the vocabulary.
        padding_idx: index of the PAD token

    Returns:
        logits: raw scalar score per input sentence. Shape is (batch_size,)
    """
  def __init__(self, emb_size, vocab_size, padding_idx=0):
      super().__init__()
      # Create an embedding layer that maps word indices to vectors
      # padding_idx=0 ensures PAD embeddings are always zeros and not updated during training
      self.embd = nn.Embedding(vocab_size, emb_size, padding_idx=padding_idx)

      # Create weight and bias parameters with nn.Linear to compute sentence embedding into single logit
      self.linear = nn.Linear(emb_size, 1)
      # Store embedding size of input features per sample and vocab_size
      self.emb_size = emb_size
      self.vocab_size = vocab_size
  
  def forward(self, ids, att_ids):
      # Convert attention mask to float for further multiplication
      mask = att_ids.float() 
      # Extract the vector embeddings corresponding to the ids
      embeds = self.embd(ids)
      # Zero out PAD embeddings via the mask
      # mask[:, :, None]: broadcast mask across embedding dimension to zero PAD vectors
      masked = embeds * mask[:, :, None]

      # Compute the number of valid tokens per sentence
      # clamp(min=1e-6): replaces values smaller than 1e-6 with 1e-6 to ensure denominator is never zero when dividing to avoid NaN or inf
      lengths = mask.sum(dim=1).clamp(min=1e-6)

      # Average embeddings across the valid tokens to form a sentence vector
      sentences = masked.sum(dim=1) / lengths[:, None]

      # Apply logistic regression
      logits = self.linear(sentences).squeeze(1)
      return logits

def main():

    # Define seed fro PyTorch, numpy and CUDA to do trining reproducible
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # Load the IMDB dataset, which contains movie reviews labeled as positive or negative
    imdb = datasets.load_dataset("stanfordnlp/imdb")
    
    # Download the stopword data file and place it into local NLTK data folder
    nltk.download('stopwords')
    
    # Download a list of very common words (like "the", "is", "and") in English
    stop_en = [w for w in stopwords.words("english") if w != 'not']


    # Apply text preprocessing to all samples of the IMDB dataset
    # batched=True: process multiple samples at once for efficiency
    # num_proc=4: use 4 CPU processes in parallel
    # fn_kwargs: pass extra arguments (stopwords list) to the function
    clean_imdb = imdb.map(preprocess_text, batched=True, num_proc=4, fn_kwargs={'stopwords': stop_en})

    # Split the original training set into a new train and validation set
    # test_size=0.1: define 10% of the training data as validation
    # seed=42: fix random seed for reproducibility
    split = clean_imdb["train"].train_test_split(test_size=0.1, seed=42)

    # Build a new DatasetDict with train/val/test splits
    # train: training subset after split
    # val: validation subset from split
    # test: original test set from IMDB
    clean_imdb = DatasetDict({ "train": split["train"], "val": split["test"], "test": clean_imdb["test"]})

    # Construct vocabulary from training set
    # k=10000: keep the top 10,000 most frequent words
    word_to_id, id_to_word, freq = build_vocab(clean_imdb['train'], k=10000)
    
    # Add token-ids sequences and attention masks to each example
    # batched=True: process multiple samples at once
    # num_proc=4: run in parallel using 4 processes
    # fn_kwargs: provide word_to_id mapping and max sequence length
    final_imdb = clean_imdb.map(add_ids, batched=True, num_proc=4, fn_kwargs={'word_to_id': word_to_id, 'max_len': 250})

    # Remove raw text fields ('text' and 'words') to leave only numerical features
    # with_format("torch"): make dataset return PyTorch tensors directly
    final_imdb = final_imdb.remove_columns(['text', 'words']).with_format("torch")
    
    # Move the model to GPU if it is possible 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Set the dimensionality of the word embeddings (vector of size 64)
    embed_dim = 64
    
    # Set samples amount for each batch 
    batch_size = 32
    
    # Number of full passes (iterations) over the training data
    epochs = 30
    # Define learning rate for SGD
    lr = 0.02
    # Early stopping patience to control training improvement for prevent redundant computation
    patience = 3
    
    # Calculate the vocabulary size
    vocab_size = len(word_to_id)
    
    # Create an instance of the LogReg model with the given embedding dimension and vocabulary size
    # to(device): move the model to the appropriate device (CPU or GPU) for training
    model = LogReg(embed_dim=embed_dim, vocab_size=vocab_size, padding_idx=word_to_id["<PAD>"]).to(device)
    
    # Initialize the SGD optimizer to update model parameters (weights & bias)
    # model.parameters(): parameters of the model from nn.Linear
    # lr: learning rate
    # momentum: smooth updates by adding a fraction of the previous update to the current one
    # weight_decay=1e-4: L2 regularization term to prevent overfitting by penalizing large weights
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    
    # Binary cross-entropy loss with built-in sigmoid activation for binary classification
    loss_func = nn.BCEWithLogitsLoss()
    
    # Create a train dataset object
    train_dataset = MyDataset(final_imdb['train']['ids'], final_imdb['train']['attention_ids'], final_imdb['train']['label'])
    
    #Create a DataLoader to enable batching
    #batch_size=32: gives 32 samples per batch
    #shuffle=True: randomizes samples order each epoch
    # pin_memory=(device.type=="cuda"): copy tensors into page-locked memory to speed up host→GPU transfer (useful for CUDA; ignored on CPU/MPS)
    # - num_workers=2: use 2 subprocesses to load the data in parallel to speeds up data loading
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=(device.type=="cuda"), num_workers=2)

    # Create a validation dataset object
    val_dataset   = MyDataset(final_imdb['val']['ids'], final_imdb['val']['attention_ids'], final_imdb['val']['label'])
    #Create a DataLoader to enable batching
    #batch_size=32: gives 32 samples per batch
    #shuffle=False: keep a fixed, deterministic order for validation
    # pin_memory=(device.type=="cuda"): copy tensors into page-locked memory to speed up host→GPU transfer (useful for CUDA; ignored on CPU/MPS)
    # num_workers=2: use 2 subprocesses to load the data in parallel to speeds up data loading
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=(device.type=="cuda"), num_workers=2) 
    
    # Create a test dataset object
    test_dataset = MyDataset(final_imdb['test']['ids'], final_imdb['test']['attention_ids'], final_imdb['test']['label'])
    # Create a DataLoader to enable batching
    # batch_size=32: gives 32 samples per batch
    # shuffle=False: samples order each epoch is same
    # pin_memory=(device.type=="cuda"): copy tensors into page-locked memory to speed up host→GPU transfer (useful for CUDA; ignored on CPU/MPS)
    # num_workers=2: use 2 subprocesses to load the data in parallel to speeds up data loading
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=(device.type=="cuda"), num_workers=2)
    
    @torch.no_grad()
    def evaluate(loader):
        """
        Evaluate the model on a given DataLoader without tracking gradients
    
        Args:
          loader: DataLoader that yields batches of (input_ids, attention_masks, labels)
    
        Returns:
          avg_loss: average loss across all batches
          accuracy: ratio of correctly predicted samples over total samples
        """
        # Set the model in evaluation mode
        model.eval()
        # Initialize counters:
        # total: number of samples seen
        # correct: number of correctly classified samples
        # losses: list to store loss for each batch
        total, correct, losses = 0, 0, []

        # Loop through each batch from the DataLoader
        # ids: input token ids
        # att: attention masks
        # labels: truth binary labels
        for ids, att, labels in loader:
            # Move batch data to the selected device (CPU or GPU)
            ids, att, labels = ids.to(device), att.to(device).float(), labels.to(device)
            # Forward pass to compute model predictions (logits) for the batch
            logits = model(ids, att)
            # Compute batch loss against truth labels
            loss = loss_func(logits, labels.float())
            # Store scalar loss value
            losses.append(loss.item())
            # Convert logits to binary predictions (0 or 1) using sigmoid and threshold
            preds = (logits.sigmoid() > 0.5).long()
            # Update count of correct predictions
            correct += (preds == labels.long()).sum().item()
             # Update total number of samples processed
            total += labels.size(0)
        # Compute and return average loss across all batches and accuracy
        return float(np.mean(losses)), (correct / total if total > 0 else 0.0)
    
    # Initialize variables for tracking the best validation loss and early stopping
    # Variable to save best validation loss during training
    best_val_loss = float("inf")
    # Epoch number of the best model
    best_epoch = -1
    # Counter of sequntional epochs without improvement for early training stopping
    epochs_no_improve = 0
    # Filename to save the best model checkpoint
    model_name = "best_model.pt"

    for epoch in range(1, epochs + 1):
        # Set the model to training mode
        model.train()
        # List to store loss values for each batch
        bce_all = []
        # Counter for correct predictions
        correct = 0   
    
        # Iterate through mini-batches from the training DataLoader
        for ids, att, labels in train_loader:
            # Move input tensors to the selected device (CPU or GPU)
            ids, att, labels = ids.to(device), att.to(device).float(), labels.to(device).float()
    
            # Forward pass to compute model predictions (logits)
            logits = model(ids, att)
    
            # Convert logits to binary predictions (0 or 1) using sigmoid and threshold
            preds = (logits.sigmoid() > 0.5).long()

            # Update count of correct predictions
            correct += (preds == labels.long()).sum().item()

            # Compute loss for the batch
            loss = loss_func(logits, labels.float())
    
            # Clear the accumulated gradients from the model to prevent buildup
            optimizer.zero_grad()
            
            # Compute gradients of loss for weight and bias model parameters
            loss.backward()
    
            # Clip gradients with limit norm to 1.0 to avoid exploding gradients 
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
          
            # Perform optimization step, which updates the model's parameters using the gradients
            optimizer.step()
    
            # Track the scalar loss value
            bce_all.append(loss.item())
        
        # Compute average train loss for all batches
        train_loss = float(np.mean(bce_all))
        # Compute train accuracy
        train_acc = correct / len(train_loader.dataset)

        # Evaluate model on validation set
        val_loss, val_acc = evaluate(val_loader)
        
        # Print the current epoch number, average loss and training accuracy for train and validation sets
        print(f"Epoch {epoch:>2} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # If validation loss improved, save model checkpoint
        if val_loss < best_val_loss - 1e-6:
            # Update best validation loss value
            best_val_loss = val_loss
            # Update best epoch value
            best_epoch = epoch
            # Reset patience counter
            epochs_no_improve = 0

            # Save model checkpoint with training state and metadata
            torch.save({
                # Current epoch number
                "epoch": epoch,
                # Learned weights and biases of the model
                "model_state_dict": model.state_dict(),
                # Optimizer state with info about hyperparameters and internal buffers
                "optimizer_state_dict": optimizer.state_dict(),
                # Validation loss at this checkpoint
                "val_loss": val_loss,
                # Validation accuracy at this checkpoint
                "val_acc": val_acc,
                # Vocabulary size used in embedding layer
                "vocab_size": vocab_size,
                # Dimension of word embeddings
                "embed_dim": embed_dim,
                # Mapping from words to their integer ids
                "w_to_id": word_to_id,
            }, model_name)
            print(f" Saved best model: {model_name} during (epoch {epoch})")
        else:
            # Increment patience counter in no validation loss improvement case
            epochs_no_improve += 1
             # Stop training early if patience is exceeded
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, best val loss {best_val_loss:.4f})")
                break
    
    # Load best model weights from saved checkpoint
    model_param = torch.load(model_name, map_location=device)
    model.load_state_dict(model_param["model_state_dict"])
    # Evaluate best model on test set
    test_loss, test_acc = evaluate(test_loader)
    print(f"Best epoch {model_param['epoch']} Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}")
    print(f"Model weights are saved in: {model_name}")

if __name__ == "__main__":
    try:
        # Set multiprocessing start method to 'spawn'
        mp.set_start_method("spawn")
    except RuntimeError:
        # Ignore the error if multiprocessing start method already was set to 'spawn'
        pass
    # Run main training loop
    main()