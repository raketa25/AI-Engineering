import ollama
from ollama import Client

# Explicitly connect to IPv4 localhost (this fixes most Git Bash issues)
client = Client(host='http://127.0.0.1:11434')

chunk = 'Hello world'

result = client.embed(
    model='mxbai-embed-large',
    input=chunk
)

embedding = result['embeddings'][0]

print("Success!")
print("Embedding dimension:", len(embedding), '\n')  # add a newline for better readability
print("First 10 values:", result['embeddings'][0][:10], '\n')  # add a newline for better readability
print('\n')                                                 # add a newline for better readability
print("Full embedding:", result['embeddings'][0])            # All 1024 numbersprint

# Old version of the same code:
# from ollama import embeddings

# chunk = 'Hello world'

# result = embeddings(
#     model='mxbai-embed-large', 
#     prompt=chunk
#     )


# For future use:
# import ollama

# def get_embedding(text: str):
#     result = ollama.embed(
#         model='mxbai-embed-large',
#         input=text
#     )
#     return result['embeddings'][0]

# # Usage
# embedding = get_embedding("Hello world")
# print(len(embedding))        # → 1024
# print(embedding[:10])