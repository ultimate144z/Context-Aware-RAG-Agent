# Contributing

Contributions are welcome. This document covers the basics.

## Ways to contribute

- **Bug reports** — Open an issue with steps to reproduce, your OS, and Python version.
- **Feature requests** — Open an issue describing the use case. The more concrete the better.
- **Pull requests** — For bug fixes or small improvements, open a PR directly. For larger changes, open an issue first to discuss the approach.

## Local setup

```bash
git clone https://github.com/ultimate144z/Context-Aware-RAG-Agent.git
cd Context-Aware-RAG-Agent
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
ollama pull mistral
```

## Code style

- Follow the existing structure — one responsibility per module.
- Keep config values in `config/` rather than hardcoding them in source.
- New retrieval or chunking strategies belong in their respective `src/` subdirectory.

## Pull request checklist

- [ ] Code runs without errors on Linux/Mac and Windows
- [ ] No new hardcoded paths or API keys
- [ ] `requirements.txt` updated if new dependencies are added (with minimum version pins)
- [ ] Brief description in the PR body explaining what changed and why

## Questions

Open an issue or email sarimfarooq1212@gmail.com.
