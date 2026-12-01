[![Pal Code](img/banner.png)](img/banner.png)

[![PyPI](https://img.shields.io/pypi/v/pal-code?color=9e1b32&label=PyPI)](https://pypi.org/project/pal-code/)
[![Python](https://img.shields.io/badge/python-3.10%20to%203.14-1c1c1c)](https://pypi.org/project/pal-code/)
[![OS](https://img.shields.io/badge/OS-Windows%20%7C%20macOS%20%7C%20Linux-1c1c1c)](#how-to-use)
[![Downloads](https://static.pepy.tech/badge/pal-code)](https://pepy.tech/project/pal-code)
[![License: MIT](https://img.shields.io/badge/license-MIT-9e1b32)](LICENSE)

## Table of Contents

| | |
|---|---|
| 1. [What is Pal Code?](#what-is-pal-code) | 4. [How to Use:](#how-to-use) |
| 2. [Why Pal Code?](#why-pal-code) | 5. [Results:](#results) |
| 3. [Architecture:](#architecture) | 6. [Downloads:](#downloads) |

## What is Pal Code?

AI agents run out of tokens before the task is even over. Every time an agent plans, writes, tests or fixes code, a plain chat client sends the whole conversation and the project files to the model again, and the token limit is gone long before the work is done.

**Pal Code is your token saving coding assistant.** It runs in your terminal (`pal cli`) or your browser (`pal web`), works with local models (Ollama) and API models (OpenAI, Anthropic, Gemini, Groq, DeepSeek, Mistral, Together, OpenRouter and any LiteLLM model), and comes with three agents: **Ask**, **Plan** and **Build**.

In its backend runs our AI operating system architecture, which decides for every request what really needs to be sent and which model needs to receive it:

1. **Code graph:** built once from the syntax tree of your project, so a request receives only the functions and classes it needs, not whole files.
2. **Input and output compression:** a small local model trims your message, a verifier checks that the meaning was kept, and output rules keep the answer short.
3. **Model routing:** the local model decides which model a task needs, so easy requests never reach the expensive model.
4. **Scheduling:** asynchronous, first come, first served scheduling for agents, and priority scheduling for background work.
5. **LRU-K memory:** notes from earlier chats are kept in memory and moved to disk once 80% of the limit is crossed.

Everything works under one context budget of 10,000 tokens, and files the model has already seen are never sent again unless they change.

## Why Pal Code?

We surveyed 40 software professionals from 31 organizations, including technology companies, IT services firms, financial organizations and startups. **87.5% of them hit token limits during their regular work**, and 96.9% said they would use a tool like Pal Code for their daily work.

[![Survey questions](img/survey_questions.png)](img/survey_questions.png)
*Figure 1: Survey questions and the share of Yes answers, with 95% Wilson intervals.*

| Question | Yes | No | Yes (%) |
|---|:---:|:---:|:---:|
| Q1. Do you currently hit token limits during regular work? | 35 | 5 | 87.5 |
| Q2. Would you like to use the tool for your daily work or while building products or projects? | 31 | 1 | 96.9 |
| Q3. Would you pay INR 100 or more for monthly access? | 28 | 4 | 87.5 |
| Q4. Would you pay INR 500 or more for monthly access? | 9 | 23 | 28.1 |
| Q5. Would you pay INR 500 or more for lifetime access? | 25 | 7 | 78.1 |
| Q6. Would you pay INR 1,000 or more for lifetime access? | 21 | 10 | 67.7 |

Willingness to pay depends on the pricing model: for a monthly plan it falls from 87.5% at INR 100 to 28.1% at INR 500, while for lifetime access it falls only from 78.1% to 67.7%.

[![Willingness to pay](img/survey_pricing.png)](img/survey_pricing.png)
*Figure 2: Willingness to pay for a monthly plan and for lifetime access.*

## Architecture:

Pal Code has three layers. The **application layer** holds the agents, the two interfaces and the agent SDK. The **kernel layer** holds every component that needs a language model, together with the trackers that count the tokens used and saved by each of them. Requests that need no model, such as reading a file, go straight to the operating system and never reach a model. The architecture is inspired by [AIOS](https://github.com/agiresearch/AIOS).

[![Architecture](img/architecture.png)](img/architecture.png)
*Figure 3: Architecture of Pal Code.*

### How a request flows

Every message goes through the same steps, from the cheapest to the most expensive: a direct answer when no model is needed (arithmetic, the time), the router, the input saver, the context manager (history, documents, code graph and notes under one budget), the prompt builder, the scheduler, the model wrapper and finally the trackers.

[![Request flow](img/request_flow.png)](img/request_flow.png)
*Figure 4: Path of one message through Pal Code.*

## How to Use:

### Step 1: Requirements

* Python 3.10 to 3.14 (3.12 recommended).
* For local models: [Ollama](https://ollama.com/download) and a GPU. Without a GPU, Pal Code uses API models and turns its local helper jobs off.

### Step 2: Install and start

Install Pal Code, go to your project and open the terminal interface:

```bash
pip install pal-code && cd my-project && pal cli
```

Or open the browser interface (it runs only on your computer, at `http://127.0.0.1:5000`):

```bash
pip install pal-code && cd my-project && pal web
```

On the first run, Pal Code checks your GPU, offers to install Ollama if it is missing, starts it and downloads a main model and a small helper model that fit your GPU.

### Step 3: Add an API key (optional)

To use an API model, put the key in a `.env` file in your project or in your shell, for example `OPENAI_API_KEY=...`, then start Pal Code with that provider:

```bash
pal cli --provider openai --model gpt-4o
```

Keys are read from your computer only and are never saved by Pal Code.

### Step 4: Pick an agent and build

| Agent | What it does |
|---|---|
| **Ask** | Answers questions about your code and your documents. |
| **Plan** | Writes a numbered plan before anything is changed. |
| **Build** | Writes and changes the code, and shows every file live. |

Press **Tab** to switch agents. Commands start with a backslash:

| Command | What it does |
|---|---|
| `\tokens` | Shows the tokens used and saved for every request. |
| `\set-model <provider>:<model>` | Switches the model, for example `\set-model qwen2.5-coder:7b`. |
| `\key <provider> <key>` | Sets an API key for this session only. |
| `\help` | Lists every command. |

[![Terminal start screen](img/cli_start.png)](img/cli_start.png)
*Figure 5: `pal cli`: the start screen with the agent and model selectors.*

[![Terminal build view](img/cli_build.png)](img/cli_build.png)
*Figure 6: `pal cli`: the live view while the Build agent writes the files.*

[![Web home page](img/web_home.png)](img/web_home.png)
*Figure 7: `pal web`: the home page with the provider, model and routing controls.*

[![Web chat](img/web_chat.png)](img/web_chat.png)
*Figure 8: `pal web`: three requests answered without any model call, so three API calls were avoided.*

### Step 5: Measure your own savings

Compare a plain chat client with Pal Code on your own task:

```bash
pal bench "build a todo app with a REST API"
```

## Results:

We gave Pal Code a common task of an AI engineer: building a retrieval-augmented chatbot over project documentation (load the files, chunk them, embed them with a local model, store them in ChromaDB, and add an API endpoint with source citations), then add a unit test and explain the pipeline. The task was run as a plain chat and through Pal Code, both with the local Mistral 7B model.

| Metric | Plain chat | Pal Code | Saved |
|---|:---:|:---:|:---:|
| Total tokens | 35,386 | 22,606 | **36.1%** ↓ |
| Input tokens | 33,659 | 19,688 | **41.5%** ↓ |
| Output tokens | 1,727 | 2,918 | -69.0% |
| Time (s) | 126.8 | 121.7 | **4.0%** ↓ |

[![RAG build result](img/result_rag_build.png)](img/result_rag_build.png)
*Figure 9: Tokens and time on the RAG chatbot build with local Mistral 7B.*

## Downloads:

Pal Code was downloaded about **1,930 times in its first four days** on PyPI, most of them on the day of release.

[![PyPI downloads](img/pypi_downloads.png)](img/pypi_downloads.png)
*Figure 10: Daily and cumulative PyPI downloads of `pal-code`. Download counts include automated mirrors.*
