# Third-party components

This repository does not redistribute third-party model binaries. Setup fetches
the following pinned upstream assets into their standard caches. Their own
licenses and acceptable-use terms apply.

| Component | Use | Terms |
|---|---|---|
| [SHIMMER](https://github.com/ruflab/shimmer) | GLW implementation | MIT |
| [EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m) | text encoder | Google model terms; gated |
| [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-pt) | text renderer | Gemma terms; gated |
| [OpenAI CLIP](https://github.com/openai/CLIP) | image encoder | MIT |
| [Stable UnCLIP 2.1](https://huggingface.co/sd2-community/stable-diffusion-2-1-unclip-small) | image renderer | OpenRAIL++ |
| [LAION CLAP](https://github.com/LAION-AI/CLAP) | audio encoder | upstream terms |
| [AudioLDM](https://huggingface.co/cvssp/audioldm-m-full) | audio renderer | CC BY-NC-SA 4.0 |
| [FlowBind assets](https://huggingface.co/yeonwoo378/flowbind) | text/audio bridges and CLAP weights | upstream terms |

AudioLDM's non-commercial and share-alike terms apply to its generated audio.
The MIT license of this repository does not replace any term above.

The demo contains three small, attributed source excerpts so the notebook works
after setup. They are not covered by the checkpoint's CC BY 4.0 license:

- COCO image `COCO_val2014_000000550365`; underlying Flickr contributor rights
  apply. See [COCO terms](https://cocodataset.org/dataset/termsofuse.htm).
- AudioCaps item `105928`; sourced from YouTube and supplied for academic use.
  See the [AudioCaps README](https://github.com/cdjkim/audiocaps/blob/master/README.md).
- VGGSound item `ZRC7nfJChUc_000007`; underlying video-owner rights apply. See
  the [VGGSound page](https://robots.ox.ac.uk/~vgg/data/vggsound/).

