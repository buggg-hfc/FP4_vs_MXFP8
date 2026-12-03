# Test data attribution

## GSM8K main test

GSM8K by OpenAI. Copyright (c) 2021 OpenAI. The file `gsm8k_test.jsonl` contains the original official test JSONL bytes. Its 1,319 ordered question and answer records were also compared with the Hugging Face `main/test` snapshot and matched. The MIT license is included in `LICENSE-GSM8K.txt`.

- Original file: https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl
- Published snapshot: https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main
- Citation: Karl Cobbe et al., “Training Verifiers to Solve Math Word Problems” (2021), https://arxiv.org/abs/2110.14168
- JSONL SHA-256: `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`
- Hugging Face source test parquet SHA-256: `ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59`

## AI2 Reasoning Challenge / ARC-Challenge test

Dataset by the Allen Institute for AI. Citation: Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord, “Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge” (2018), https://arxiv.org/abs/1803.05457. The dataset card credits lewtun, patrickvonplaten, and thomwolf for the Hugging Face dataset contributions.

The source dataset is marked CC BY-SA 4.0. The bundled `arc_challenge_test.jsonl` is provided under the same license. It contains the 1,172 test questions in source order, exported from the official ARC-Challenge test parquet to UTF-8 JSON Lines. The question content, IDs, answer text, answer keys and option ordering are preserved. The full license is included in `LICENSE-ARC.txt`; this notice should accompany redistributed copies.

- Dataset card: https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md
- Source file: https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet
- License: https://creativecommons.org/licenses/by-sa/4.0/
- Hugging Face source test parquet SHA-256: `62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9`
- JSONL SHA-256: `e6b72ff6d4661d55e4fcae2b816c9a874887d4e029c72241a202530437b2524a`
