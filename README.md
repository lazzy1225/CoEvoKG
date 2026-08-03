# CoEvoKG

CoEvoKG trains search agents with knowledge-graph grounded self-play. The code
contains KG-chain task generation, answer/path rewards, evidence write-back,
SGLang multi-turn rollout integration, preprocessing utilities, and evaluation
scripts.

## Repository Layout

```text
coevokg/                 core training package
data_preprocess/         question-pool and KG-chain preprocessing
evaluation/              offline answer evaluation
examples/
  train_covkg_example.sh  main training launcher
  data/                  tiny schema examples
  sglang_multiturn/      retrieval service config and server helpers
verl/                    vendored veRL snapshot used by this project
requirements.txt         pinned Python dependencies
environment.yml          conda environment template
```

The vendored `verl/` directory is intentional. CoEvoKG imports veRL internals and
uses local synchronization fixes, so do not replace it with an upstream checkout
unless the local changes are re-applied.

## Quick Start

The fastest smoke check does not require model weights or GPUs:

```bash
conda create -n coevokg python=3.10 -y
conda activate coevokg
pip install -r requirements.txt
pip install -e ./verl
export PYTHONPATH=$PWD/verl:$PWD

python -m compileall -q coevokg data_preprocess evaluation verl/verl
bash -n examples/train_covkg_example.sh
python data_preprocess/prepare_data.py --help
python evaluation/judge_eval.py --help
```

For a real training run, prepare the external assets below and export paths:

```bash
export MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
export DATA_PATH=/path/to/seed_question_pool
export TEST_DATA_PATH=/path/to/train_val_question_pool
export CHAIN_DATA_NAS=/path/to/train_chain_pool_with_relations.jsonl
export OUTPUT_DIR=/path/to/output_coevokg

export SEARCH_IP=127.0.0.1
export SEARCH_PORT=8000

export COEVOKG_BASE_URL=http://judge-host:5000/v1
export COEVOKG_MODEL=judge-model
export COEVOKG_API_KEY=<YOUR_API_KEY>
export COEVOKG_MODEL_SLOT_TOTALS=${COEVOKG_MODEL}:16

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SWANLAB_MODE=offline

bash examples/train_covkg_example.sh
```

## Required External Assets

Large assets are not bundled in this repository:

- base model weights, for example Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct;
- seed/fallback question pool from source benchmark training splits;
- training-time validation question pool disjoint from final evaluation data;
- train-only KG chain pool with relation labels;
- Wikipedia/KILT corpus, FAISS index, and dense retriever weights;
- a running retrieval server;
- an OpenAI-compatible endpoint for quality checking and reward judging.

Public resources used in the paper include:

```text
Final evaluation data:  https://huggingface.co/datasets/Quark-LLM/SSP
Dense retriever model:  https://huggingface.co/intfloat/e5-base-v2
KILT source data:       https://github.com/facebookresearch/KILT
```

## Data Preparation

CoEvoKG uses three training-time inputs:

```text
DATA_PATH       seed/fallback QA pool from source benchmark training splits
TEST_DATA_PATH  training-time validation QA pool from training data
CHAIN_DATA_NAS  train-only KG chain pool used by the proposer
```

The held-out `Quark-LLM/SSP` subsets are used only for final reporting. They
should not be used for training, validation, chain construction, proposer
generation, or fallback questions.

Convert filtered QA parquet files into the project question-pool format:

```bash
python data_preprocess/prepare_data.py questions-parquet \
  --input /path/to/source_train_seed_questions.parquet \
  --output /path/to/seed_question_pool.parquet \
  --split seed_fallback

python data_preprocess/prepare_data.py questions-parquet \
  --input /path/to/source_train_validation_questions.parquet \
  --output /path/to/train_val_question_pool.parquet \
  --split train_validation
```

The raw parquet should contain `question`, `answer`, and `source_dataset`.

To build a KG chain pool, start from train-split benchmark QA files and KILT
Wikipedia in MongoDB, then run:

```bash
python data_preprocess/chain_pool_pipeline/build_question_pool.py --help
python data_preprocess/chain_pool_pipeline/fill_chains_fast.py --help
python data_preprocess/chain_pool_pipeline/clean_chains.py --help
```

`clean_chains.py` produces the JSONL chain-pool format used by
`CHAIN_DATA_NAS`.

## Retrieval Service

Edit or export these paths for your local index:

```bash
export INDEX_FILE=/path/to/faiss.index
export CORPUS_FILE=/path/to/wiki_corpus.jsonl
export RETRIEVER_MODEL=/path/to/e5-base-v2
export SEARCH_PORT=8000
```

Then start the local dense retriever:

```bash
bash examples/sglang_multiturn/search_r1_like/start_server_multinode.sh
curl -s "http://${SEARCH_IP:-127.0.0.1}:${SEARCH_PORT:-8000}/retrieve" || true
```

## Evaluation

Evaluate generated answers with exact match and, optionally, an
OpenAI-compatible judge:

```bash
python evaluation/judge_eval.py \
  --input /path/to/predictions.jsonl \
  --output /path/to/eval_results.jsonl
```

For judge-based evaluation, set:

```bash
export COEVOKG_EVAL_BASE_URL=http://judge-host:5000/v1
export COEVOKG_EVAL_MODEL=judge-model
export COEVOKG_EVAL_API_KEY=<YOUR_API_KEY>
```

## Notes

- `examples/data/example_*` files are tiny schema examples only.
- The repository does not include model weights, benchmark files, retrieval
  indexes, KILT dumps, API credentials, or experiment outputs.
- Portions of the training and reward infrastructure are adapted from SSP/Quark RL; see `THIRD_PARTY_NOTICES.md` and source-file headers.
- Use `SWANLAB_MODE=offline` unless you explicitly configure SwanLab tracking.

## License

Except where otherwise noted, the original CoEvoKG code in this repository is licensed under the Apache License 2.0.

Third-party components, including vendored and adapted code, remain subject to their respective licenses and copyright notices. See the root `LICENSE` file, `THIRD_PARTY_NOTICES.md`, and any license or notice files included in the corresponding third-party directories.

## Citation

Citation information and a BibTeX entry will be added once the paper is publicly available.
