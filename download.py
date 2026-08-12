# Load model directly
from transformers import AutoModel
# The Hugging Face cache location is controlled by HF_HOME.
model = AutoModel.from_pretrained("rail-berkeley/octo-small-1.5", dtype="auto")
