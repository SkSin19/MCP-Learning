# Story generator

Run `python project/client.py` with Ollama running. Stories use the bundled
`qwen25-3b-abliterated` model by default, short guidebooks, fresh context, and
one focused revision. To use the installed 7B model instead, set
`OLLAMA_STORY_MODEL=qwen2.5:7b-instruct`.

Prefix a prompt with `research:` to use the MCP research tools instead.

To register the bundled GGUF model once from the repository root:

```powershell
ollama create qwen25-3b-abliterated -f Modelfile
```