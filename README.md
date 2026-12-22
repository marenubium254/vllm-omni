# BAGEL single-stage ordered references

Generated outputs for [vLLM-Omni #12818](https://github.com/vllm-project/vllm-omni/issues/12818), candidate [2f968e45204463d24a23bc339d6fc36e86a45888](https://github.com/marenubium254/vllm-omni/commit/2f968e45204463d24a23bc339d6fc36e86a45888). The results are generated examples, not ground truth.

The rabbit input is the [original repository file](https://github.com/vllm-project/vllm-omni/blob/74020ac95d254af3e4977832dadc4e5db9c2a2a7/tests/assets/wan22_i2v/rabbit.png). The 512 × 512 swatches are [red](red-swatch.png), [blue](blue-swatch.png) and [green](green-swatch.png).

| Red second | Blue second | Repeat red |
|---|---|---|
| ![Red condition](red.png) | ![Blue condition](blue.png) | ![Repeated red condition](repeat.png) |

[Machine-readable measurements](measurements.json) include the input order, prompt, seed, elapsed seconds, PyTorch peak allocated memory, output file SHA-256 and a trace for every visual prefix. Trace entries are [KV length, RoPE position, SHA-256 of the last layer's contiguous K then V bytes].

| Ordered inputs | Generated output | Seconds | Peak MiB | MAE vs red (0–255) |
|---|---|---:|---:|---:|
| rabbit, red | [red](red.png) | 322.9 | 6869.0 | 0.0000 |
| rabbit, blue | [blue](blue.png) | 319.7 | 6866.6 | 51.8712 |
| rabbit, red | [repeat](repeat.png) | 310.9 | 6866.6 | 0.0000 |
| rabbit | [single](single.png) | 277.5 | 6343.9 | 34.2919 |
| red, rabbit | [swap](swap.png) | 324.6 | 6867.2 | 43.5734 |
| rabbit, red, blue, green | [four](four.png) | 420.8 | 7979.0 | 44.8418 |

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
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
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

Red and repeat outputs were pixel-identical. The red and blue results differed by 51.87 on average across all RGB channel values on the 0–255 scale. Blue influenced the whole scene and red did not reliably recolor the fur. This check tests for dropped references, not image editing quality.
