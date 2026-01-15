import api_keys

import os
from huggingface_hub import InferenceClient

print("HF token found:", bool(os.getenv("HUGGINGFACEHUB_API_TOKEN")))
print("HF endpoint:", os.getenv("HF_ENDPOINT"))

client = InferenceClient(
    model="meta-llama/Llama-3.3-70B-Instruct",
    token=os.environ["HUGGINGFACEHUB_API_TOKEN"],
)

response = client.text_generation(
    "Explain Hugging Face in 3 bullet points.",
    max_new_tokens=128,
)

print("\nRESPONSE:\n", response)

