---
icon: lucide/bot
---

# AI providers

photo-tagger talks to a vision-language model through an OpenAI-compatible chat API. The model does
not have to run locally: it can be a local model, a self-hosted one, or any OpenAI-compatible
service, free or paid. Four backends are supported. [Ollama](https://ollama.com/),
[LM Studio](https://lmstudio.ai/), and [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
`llama-server` run local servers. `openai` works with any hosted OpenAI-compatible endpoint, such as
the real OpenAI API or a drop-in gateway. The HTTP calls and the structured-output decoding are
handled by [pydantic-ai](https://ai.pydantic.dev/), so the rest of the pipeline only ever sees a
validated result object.

## The backend registry

[`providers.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/providers.py)
holds the backend registry. Each one is a `ProviderBackend` (the Strategy pattern) that bundles the
three things that actually differ per backend: how to build the model-listing URL, how to parse
model ids out of the listing, and how to construct the pydantic-ai provider. The shared HTTP
plumbing (URL validation, the listing fetch, log-body truncation) is written once and reused. Adding
a backend is a single entry in the registry, so the agent setup, the `--provider` choices, and the
model check never drift apart.

| Provider  | `--provider` value | Default base URL            | Base-URL env var     | Key required |
| --------- | ------------------ | --------------------------- | -------------------- | ------------ |
| LM Studio | `lmstudio`         | `http://localhost:1234/v1`  | `LM_STUDIO_BASE_URL` | no           |
| Ollama    | `ollama`           | `http://localhost:11434/v1` | `OLLAMA_BASE_URL`    | no           |
| llama.cpp | `llamacpp`         | `http://localhost:8080/v1`  | `LLAMA_CPP_BASE_URL` | no           |
| OpenAI    | `openai`           | `https://api.openai.com/v1` | `OPENAI_BASE_URL`    | yes          |

You point photo-tagger at a backend in three ways, in order of precedence (CLI flags win):

- `--provider ollama`, `--provider lmstudio`, `--provider llamacpp`, or `--provider openai` selects
    the backend. Omit it to get LM Studio.
- `-u/--url URL` overrides the base URL. The matching env var is `LM_STUDIO_BASE_URL`,
    `OLLAMA_BASE_URL`, `LLAMA_CPP_BASE_URL`, or `OPENAI_BASE_URL`. When neither is set, the
    provider's default URL above is used.
- `-k/--api-key KEY` sets the API key. Prefer the env vars. `OLLAMA_API_KEY` is for Ollama.
    `LM_STUDIO_API_KEY` is for LM Studio, which never falls back to `OPENAI_API_KEY`.
    `LLAMA_CPP_API_KEY` is for llama.cpp, needed only for a `llama-server` started with `--api-key`.
    `OPENAI_API_KEY` is for the `openai` provider. Local servers usually do not require a key. The
    `openai` provider does. If a key is missing, it fails fast with a clear message.

The model identifier comes from `-m/--model` (or the `PHOTO_TAGGER_MODEL` env var) and defaults to
`qwen/qwen3-vl-30b`.

For example, to run against a local Ollama server with all defaults:

```bash
photo-tagger -i ./photos --provider ollama --model qwen3-vl:30b-a3b-instruct
```

Or set everything once through the environment so the flags can stay off the command line:

```bash
export OLLAMA_BASE_URL=http://localhost:11434/v1
export PHOTO_TAGGER_MODEL=qwen3-vl:30b-a3b-instruct
photo-tagger -i ./photos --provider ollama
```

!!! tip "Choosing and pulling a model"

    Use a vision-language model, since photo-tagger sends the image as input. Qwen3-VL is a good
    starting point: in LM Studio, with 8,192 tokens of context, `qwen/qwen3-vl-30b` uses about 19 GB of
    memory. If you have about 5 GB more, try `qwen/qwen4-35b-a3b` (about 24 GB). Its titles and keywords
    are more specific, but each photo takes about twice as long. For videos, Qwen4 is also the better
    choice than Gemma 4: see [Videos](../usage/videos.md#choose-a-model). With Ollama, pull Qwen3-VL
    once with `ollama pull qwen3-vl:30b-a3b-instruct`. Plain `qwen3-vl` is the version that thinks
    before each answer, which is much slower: see
    [Thinking models](../usage/cli-reference.md#thinking-models). With LM Studio, download the model
    from its UI and start the server. `create_agent()` checks the model is available before any photos
    are processed. A typo in `-m/--model` fails fast with a clear error instead of midway through a
    batch.

## How `create_agent` builds the agent

[`ai.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/ai.py) wires the
backend into a pydantic-ai `Agent`. The flow is the same for every backend:

```mermaid
flowchart LR
    A[create_agent] --> B{validate model<br/>available?}
    B -- no --> E[ProviderError]
    B -- yes --> C[OpenAIChatModel<br/>over provider]
    C --> D[Agent with<br/>GeneratedMetadata output]
```

`create_agent()` looks the backend up in the registry and resolves the base URL and API key. When no
key is configured, the `openai` backend stops here with a `ProviderError`. Next, it checks that the
requested model is actually present on the provider. The backend knows where to look: the
OpenAI-compatible `/v1/models` listing (LM Studio, llama.cpp, OpenAI) or Ollama's `/api/tags`. If
the model name is not found, it raises a `ProviderError` so the run stops before wasting time on
images. Once these checks pass, it constructs an `OpenAIChatModel` over the provider and wraps it in
an `Agent` whose `output_type` is `GeneratedMetadata`.

You can run the same model check on its own with `photo-tagger doctor`, which also checks that
ExifTool is installed. See the [CLI reference](../usage/cli-reference.md#commands).

## Structured output and retries

The agent does not return free text. pydantic-ai instructs the model to produce structured output
and decodes the response into `GeneratedMetadata`, defined in
[`models.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/models.py):

- `title`: a short title (length-capped).
- `description`: a short description (length-capped).
- `keywords`: a list of flat keywords (count-capped).
- `hierarchies`: a separate list of taxonomy chains, written specific-to-general with `<` separators
    (for example `Golden Eagle<Bird of Prey<Animal`), also count-capped.

The taxonomy lives in its own field because, constrained to the schema, the model otherwise emits
only flat keywords and the hierarchy is lost. `analyze_image_with_ai()` folds each chain back into
the keyword list before returning. This way the rest of the pipeline sees one keyword list (with `<`
chains) exactly as it did before. See [Metadata and keywords](metadata.md) for how those chains are
parsed and written.

If the model returns something that fails schema validation (a malformed payload, an over-long
field), pydantic-ai retries the call. `--retries` (env var `PHOTO_TAGGER_RETRIES`, default `5`) sets
the number of retries, so a photo gets up to `--retries` + 1 attempts. `--timeout-seconds` applies
to each model request, not to the whole photo. `--retries` does not cover a timeout: the OpenAI SDK
sends a request that timed out once more, and then the photo fails this pass and waits for the
[retry pass](pipeline.md#retry-pass), which does the same. A server that never answers thus costs
about four times the timeout per photo. For a slow model, raise `--timeout-seconds`, not
`--retries`. `analyze_image_with_ai()` runs the agent and returns an `InferenceResult` carrying the
validated metadata plus token usage and wall-clock seconds.

!!! warning "Keyword cap is silent, length caps trigger retries"

    `GeneratedMetadata` truncates an over-long keyword list silently, rather than rejecting it. A model
    that overshoots the requested keyword count does not burn retries. Over-long `title` or
    `description` fields, by contrast, fail validation and do cost a retry attempt.

## Sampling settings

These flags shape how the model generates each response. All have configuration file keys under
`[inference]` (`thinking = false` for `--no-thinking`).

| Flag                  | Env var                          | Default | Effect                                                 |
| --------------------- | -------------------------------- | ------- | ------------------------------------------------------ |
| `--temperature`       | `PHOTO_TAGGER_TEMPERATURE`       | `0.2`   | Sampling temperature (lower is more focused).          |
| `--max-tokens`        | `PHOTO_TAGGER_MAX_TOKENS`        | `1200`  | Maximum tokens to generate per image.                  |
| `--frequency-penalty` | `PHOTO_TAGGER_FREQUENCY_PENALTY` | `0.5`   | Penalizes repeated tokens to avoid loops.              |
| `--timeout-seconds`   | `PHOTO_TAGGER_TIMEOUT_SECONDS`   | `60.0`  | Timeout of one model request (not in `--retries`).     |
| `--no-thinking`       | `-`                              | off     | Asks a reasoning model not to think before it answers. |

## Keeping token use low

The model never sees the original file. Before each call,
[`image_io.py`](https://github.com/jbsilva/photo-tagger/blob/main/src/photo_tagger/image_io.py)
loads the image (rawpy for RAW, Pillow otherwise) and applies EXIF orientation. It flattens
transparency onto white, downscales the image, converts its colors to sRGB, and JPEG-encodes the
bytes that go to the model. A HEIF photo in HDR (PQ or HLG) is tone-mapped, as an HDR video is. A
full-resolution RAW or JPEG inflates token counts and slows inference for no benefit, so two flags
bound the payload:

- `--jpeg-dimensions` (env var `PHOTO_TAGGER_JPEG_DIMENSIONS`, default `640`) caps the longest side,
    in pixels, of the JPEG sent to the model.
- `--jpeg-quality` (env var `PHOTO_TAGGER_JPEG_QUALITY`, default `80`) sets the JPEG compression
    quality, from 1 to 100.

Because these inputs change the model's response, they are part of the cache key. See
[Caching and locking](caching.md) for how reruns reuse a previous result. For the full option list,
see the [CLI reference](../usage/cli-reference.md), and for the downstream keyword handling see
[Metadata and keywords](metadata.md).
