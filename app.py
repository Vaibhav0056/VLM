import argparse
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch

from vlm_v2.config import DecodeConfig
from vlm_v2.inference import Captioner


def build_app(sources, device="cpu", examples=None):
    import gradio as gr

    lock = Lock()

    @lru_cache(maxsize=len(sources))
    def load(version):
        return Captioner.load(sources[version], device)

    def caption(image, version, mode, temperature, top_k, top_p, max_tokens, grounding):
        if image is None:
            raise gr.Error("Upload an image to generate a caption.")
        settings = DecodeConfig(do_sample=mode == "Sampling", temperature=temperature,
                                top_k=int(top_k), top_p=top_p, max_new_tokens=int(max_tokens))
        with lock:
            model = load(version)
            started = time.perf_counter()
            prefix = model.encode([image])
            generated = model.model.decode(prefix, settings)[0][0]
            model.sync()
            elapsed = time.perf_counter() - started
            ablation = model.model.decode(torch.zeros_like(prefix), settings)[0][0] if grounding else ""
        return generated, f"{elapsed:.2f} s", ablation

    with gr.Blocks(title="Image captioning") as interface:
        gr.Markdown("# Image captioning")
        with gr.Row():
            with gr.Column():
                image = gr.Image(label="Image", type="pil")
                version = gr.Dropdown(list(sources), value=next(iter(sources)), label="Model")
                mode = gr.Radio(["Greedy", "Sampling"], value="Greedy", label="Decoding")
                with gr.Accordion("Decoding options", open=False):
                    temperature = gr.Slider(0.1, 2.0, value=0.7, label="Temperature")
                    top_k = gr.Slider(0, 100, step=1, value=50, label="Top-k")
                    top_p = gr.Slider(0.05, 1, value=0.9, label="Top-p")
                    max_tokens = gr.Slider(1, 100, step=1, value=40, label="Maximum new tokens")
                    grounding = gr.Checkbox(label="Compare with a zeroed visual prefix")
                button = gr.Button("Generate caption", variant="primary")
            with gr.Column():
                output = gr.Textbox(label="Caption", lines=4)
                latency = gr.Textbox(label="Inference latency")
                ablation = gr.Textbox(label="Caption with zeroed visual prefix", lines=3)
        if examples:
            gr.Examples([[str(path)] for path in examples], inputs=[image])
        button.click(caption, [image, version, mode, temperature, top_k, top_p, max_tokens, grounding],
                     [output, latency, ablation])
    return interface


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1", type=Path)
    parser.add_argument("--v2", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--examples", type=Path, nargs="*", default=[Path("sample.png")])
    args = parser.parse_args()
    sources = {version: path for version, path in (("V2", args.v2), ("V1", args.v1)) if path}
    if not sources:
        parser.error("Provide --v2 or --v1 with a checkpoint or inference export")
    build_app(sources, args.device, [path for path in args.examples if path.is_file()]).queue().launch()


if __name__ == "__main__":
    main()
