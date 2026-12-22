# BAGEL single-stage ordered references

Generated outputs for [vLLM-Omni #12818](https://github.com/vllm-project/vllm-omni/issues/12818), candidate [b387bf3c6b2b5b0e61d409b4531fc8961109fa9c](https://github.com/marenubium254/vllm-omni/commit/b387bf3c6b2b5b0e61d409b4531fc8961109fa9c). The results are generated examples, not ground truth. The subsequent sync with #12195 leaves the tested single-stage BAGEL pipeline and weights unchanged. [Previous results before integrating #12108](https://github.com/marenubium254/vllm-omni/tree/b6253e6910377c46376ed2f7951973e358001489).

## Request seed control

The request seed stays at 42. The repeat changes the global PyTorch, Python and NumPy seeds from 42 to 314159. The two red runs match pixel for pixel and have identical VAE latent and KV digests. The first reference matches the single-input run, and adding two more references preserves both existing prefixes. Each entry in `vae_trace` stores the seed passed to the encoder and the SHA-256 digest of the contiguous latent tensor bytes. The first image uses #12108's VAE seed. Each subsequent index is XORed into the seed starting at bit 16 to keep reference streams distinct without colliding with small per-tile offsets.

The rabbit input is the [original repository file](https://github.com/vllm-project/vllm-omni/blob/74020ac95d254af3e4977832dadc4e5db9c2a2a7/tests/assets/wan22_i2v/rabbit.png). The 512 × 512 swatches are [red](red-swatch.png), [blue](blue-swatch.png) and [green](green-swatch.png).

| Red second | Blue second | Repeat red |
|---|---|---|
| ![Red condition](red.png) | ![Blue condition](blue.png) | ![Repeated red condition](repeat.png) |

[Machine-readable measurements](measurements.json) include the input order, prompt, seed, elapsed seconds, PyTorch peak allocated memory, output file SHA-256 and a trace for every visual prefix. Trace entries are [KV length, RoPE position, SHA-256 of the last layer's contiguous K then V bytes].

| Ordered inputs | Generated output | Seconds | Peak MiB | MAE vs red (0–255) |
|---|---|---:|---:|---:|
| rabbit, red | [red](red.png) | 328.1 | 6869.0 | 0.0000 |
| rabbit, blue | [blue](blue.png) | 328.9 | 6866.6 | 54.5604 |
| rabbit, red | [repeat](repeat.png) | 312.4 | 6866.6 | 0.0000 |
| rabbit | [single](single.png) | 273.4 | 6343.9 | 35.0284 |
| red, rabbit | [swap](swap.png) | 315.8 | 6867.2 | 43.5055 |
| rabbit, red, blue, green | [four](four.png) | 414.4 | 7979.0 | 47.5819 |

The single, swapped and four-input runs deliberately keep the same two-image instruction. They test execution and ordering, not prompt adherence. To reproduce them, replace the reference list below with the input sequence from the table. The four-input case uses green RGB (40, 224, 95) last.

Use [ByteDance-Seed/BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/tree/5019f57d168e5816e8f3f701b17cc816bb7cf24b) in BF16. Both safetensors files matched their upstream SHA-256 values. The test used Python 3.12, vLLM 0.35.0, PyTorch 2.14.0+cu132 on an RTX 4080 Laptop GPU, WSL2. Run from the repo root with a loaded, single-rank BagelPipeline named p.

```python
import random
import numpy as np
import torch
from PIL import Image
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

first = Image.open("tests/assets/wan22_i2v/rabbit.png").convert("RGB")
prompt = "Change the color of the rabbit's fur in image 1 to match the solid color in image 2. Keep the same rabbit, pose and background."
for label, rgb in [("red", (242, 18, 20)), ("blue", (15, 40, 234)), ("repeat", (242, 18, 20))]:
    ambient = 314159 if label == 'repeat' else 42
    torch.manual_seed(ambient)
    random.seed(ambient)
    np.random.seed(ambient)
    refs = [first, Image.new("RGB", (512, 512), rgb)]
    sampling = OmniDiffusionSamplingParams(seed=42, height=384, width=384, num_inference_steps=10)
    result = p._forward_single(
        {"prompt": prompt, "modalities": ["image"], "multi_modal_data": {"image": refs}},
        sampling,
    )
    image = result.output["payload"]["image"]
    (image[0] if isinstance(image, list) else image).save(label + ".png")
```

On this 12 GB machine the harness reused a single decoder layer and loaded the corresponding BF16 weights for each of the 28 layer indices from disk via pinned CPU memory. It set the decoder and self-attention layer indices before each call. Timing includes weight transfers and output saving, excludes model initialization, and is not representative of normal deployment.

Red and repeat outputs were pixel-identical. The red and blue results differed by 54.56 on average across all RGB channel values on the 0–255 scale. Blue influenced the whole scene and red did not reliably recolor the fur. This check tests for dropped references, not image editing quality.
