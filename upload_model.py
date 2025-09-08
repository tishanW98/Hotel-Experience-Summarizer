from huggingface_hub import HfApi

# Initialize API
api = HfApi()

# Upload model and tokenizer
api.upload_folder(
    folder_path="./model/bart-hotel-summary",
    repo_id="tishanw/bart-hotel-summarizer",
    repo_type="model",
    commit_message="Upload fine-tuned BART hotel summarizer"
)
