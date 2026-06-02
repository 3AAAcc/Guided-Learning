# Guided Learning Dataset

This repository contains a first-stage Chinese education-domain dataset inspired by the DOLOMITES benchmark structure. The dataset is designed for research on proactive information gathering in educational assistance.

## Goal

The dataset represents underspecified learner requests. Each record contains visible information that a learner might initially provide, plus hidden information that a good assistant would need to ask about before giving a personalized learning plan, exam strategy, project roadmap, or remediation plan.

## Files

```text
data/tasks.jsonl                  # 500 first-stage task records
docs/dataset/schema.md                    # field definitions and expected distribution
scripts/generate_tasks.py         # local generator plus provider-neutral LLM API mode
scripts/validate_tasks.py         # dataset validator
tests/test_validate_tasks.py      # validator unit tests
config/api_config.example.json    # blank API config template for DeepSeek/Qwen/etc.
research_notes.md
```

## Dataset Structure

Each record contains the DOLOMITES-style four fields:

- `o`: task objective
- `i`: explicit user input
- `p`: hidden learner profile and context
- `s`: hidden output specification

It also contains:

- `profile_fields`: structured learner profile fields derived from `p`
- `output_requirements`: checklist items derived from `s`
- `metadata`: language, source, and split

The `domain` field is normalized to an English snake_case slug, such as `mathematics`, `language_learning`, or `programming`. Chinese subject names should appear in the natural-language fields instead of `domain`.

In later proactive-information-gathering experiments, `o + i` should be visible to the assistant, while `p + s` should be hidden.

## Distribution

| Task type | Count |
| --- | ---: |
| `skill_learning` | 200 |
| `exam_preparation` | 100 |
| `project_based` | 100 |
| `diagnosis_remediation` | 100 |

Split:

| Split | Count |
| --- | ---: |
| `train` | 400 |
| `dev` | 50 |
| `test` | 50 |

## Regenerate Without API

The default mode is local and deterministic. It does not call any external model.

```bash
python3 scripts/generate_tasks.py --output data/tasks.jsonl
```

## Regenerate With A Third-Party LLM API

The API path is intentionally left provider-neutral for DeepSeek, Qwen, or another OpenAI-compatible chat-completions service.

1. Copy the example config:

```bash
cp config/api_config.example.json config/api_config.json
```

2. Fill these fields in `config/api_config.json`:

```json
{
  "base_url": "YOUR_CHAT_COMPLETIONS_ENDPOINT",
  "api_key": "YOUR_API_KEY",
  "model": "YOUR_MODEL_NAME"
}
```

3. Run LLM generation:

```bash
python3 scripts/generate_tasks.py --mode llm --api-config config/api_config.json --output data/tasks.jsonl
```

Useful options:

```bash
# Generate a small smoke-test file before spending money on the full dataset.
python3 scripts/generate_tasks.py --mode llm --api-config config/api_config.json --output data/tasks.llm_smoke.jsonl --batch-size 1 --max-records 2

# Resume from an existing checkpoint if a long API run times out.
python3 scripts/generate_tasks.py --mode llm --api-config config/api_config.json --output data/tasks.jsonl --batch-size 5 --max-records 500 --resume --retries 3
```

Do not commit real API keys.

## Validate

```bash
python3 scripts/validate_tasks.py data/tasks.jsonl
```

Expected output:

```text
validation passed: 500 records
```

## Test

```bash
python3 -m unittest tests/test_validate_tasks.py -v
```

## Current Scope

This first stage only builds the base task dataset. It does not include simulated dialogues, reward labels, final answers, model fine-tuning, or PPO/RFT training.
