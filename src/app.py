import utils.transport
import utils.session
import gradio as gr
from transformers import pipeline

MODEL_REPO = "your-username/bart-hotel-summary"  # 👈 change to your HF repo

summarizer = pipeline("summarization", model=MODEL_REPO)


def summarize_reviews(text):
    result = summarizer(text, max_length=120, min_length=40, do_sample=False)
    return result[0]["summary_text"]


demo = gr.Interface(
    fn=summarize_reviews,
    inputs=gr.Textbox(lines=10, placeholder="Paste hotel reviews here..."),
    outputs="text",
    title="Hotel Review Summarizer",
    description="Enter hotel reviews and get a summary of pros and cons."
)

if __name__ == "__main__":
    demo.launch()
