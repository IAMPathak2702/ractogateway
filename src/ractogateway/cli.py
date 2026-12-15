"""``ractogateway`` command-line interface.

Commands::

    ractogateway chat MODEL [MESSAGE]     one-off chat (reads stdin when MESSAGE is omitted)
    ractogateway serve                    OpenAI-compatible HTTP gateway
    ractogateway providers                list provider prefixes and their API-key variables
    ractogateway version                  print the installed version

Examples::

    ractogateway chat anthropic/claude-sonnet-5-5 "Explain Python generators"
    git diff | ractogateway chat openai/gpt-4o --system "Review this diff" --stream
    ractogateway serve --port 8000 --model smart=anthropic/claude-sonnet-5-5,openai/gpt-5.5
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ractogateway",
        description="One interface for OpenAI, Claude, Gemini, Bedrock, Ollama and Hugging Face.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="Send one message and print the reply.")
    chat.add_argument("model", help="'provider/model', e.g. anthropic/claude-sonnet-5-5")
    chat.add_argument("message", nargs="?", help="Message text (default: read from stdin).")
    chat.add_argument("--system", help="System instructions for the model.")
    chat.add_argument("--temperature", type=float, default=None)
    chat.add_argument("--max-tokens", type=int, default=4096)
    chat.add_argument("--retries", type=int, default=2, help="Attempts per call (default 2).")
    chat.add_argument("--stream", action="store_true", help="Print tokens as they arrive.")
    chat.add_argument("--json", action="store_true", help="Print content, usage and cost as JSON.")

    serve = sub.add_parser("serve", help="Run the OpenAI-compatible HTTP gateway.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--config", help="JSON or YAML file with GatewayServerConfig settings.")
    serve.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="ALIAS=SPEC[,SPEC...]",
        help="Model alias; several comma-separated specs form a fallback chain.",
    )
    serve.add_argument(
        "--only-aliases",
        action="store_true",
        help="Reject model names that are not configured aliases (the default).",
    )
    serve.add_argument(
        "--allow-any-model",
        action="store_true",
        help="Also accept any 'provider/model' string, not only the aliases.",
    )
    serve.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="Allow a non-local --host without --api-key (auth enforced by a proxy).",
    )
    serve.add_argument(
        "--api-key",
        action="append",
        default=[],
        help="Bearer token clients must send (repeatable).",
    )
    serve.add_argument("--retries", type=int, default=None, help="Attempts per provider.")
    serve.add_argument("--pii", action="store_true", help="Redact PII from inputs.")
    serve.add_argument(
        "--block-injection", action="store_true", help="Reject prompt-injection attempts."
    )
    serve.add_argument("--prompt-caching", action="store_true", help="Enable prompt caching.")
    serve.add_argument(
        "--budget-usd-per-day", type=float, default=None, help="Per-client daily spend limit."
    )

    sub.add_parser("providers", help="List provider prefixes and API-key variables.")
    sub.add_parser("version", help="Print the installed version.")
    return parser


def _read_message(arg: str | None) -> str:
    if arg is not None:
        return arg
    if sys.stdin.isatty():
        raise SystemExit("error: give a MESSAGE or pipe text on stdin")
    return sys.stdin.read()


def _cmd_chat(args: argparse.Namespace) -> int:
    from ractogateway._models.chat import ChatConfig
    from ractogateway.factory import get_kit
    from ractogateway.resilience import RetryPolicy
    from ractogateway.server._convert import raw_system_prompt

    message = _read_message(args.message).strip()
    if not message:
        raise SystemExit("error: the message is empty")
    retry = RetryPolicy(max_attempts=args.retries) if args.retries > 1 else None
    kit = get_kit(args.model, retry=retry)
    fields: dict[str, Any] = {"user_message": message, "max_tokens": args.max_tokens}
    if args.system:
        fields["prompt"] = raw_system_prompt(args.system, json_mode=False)
    if args.temperature is not None:
        fields["temperature"] = args.temperature
    config = ChatConfig(**fields)

    if args.stream:
        for chunk in kit.stream(config):
            if chunk.delta.text:
                sys.stdout.write(chunk.delta.text)
                sys.stdout.flush()
        sys.stdout.write("\n")
        return 0

    response = kit.chat(config)
    if args.json:
        out = {
            "model": response.model,
            "content": response.content,
            "usage": response.usage,
            "cost_usd": response.cost_usd,
            "finish_reason": response.finish_reason.value,
        }
        print(json.dumps(out, indent=2))
    else:
        print(response.content or "")
    return 0


def _parse_alias(text: str) -> tuple[str, str | list[str]]:
    alias, sep, spec = text.partition("=")
    if not sep or not alias.strip() or not spec.strip():
        raise SystemExit(f"error: --model expects ALIAS=SPEC, got {text!r}")
    specs = [s.strip() for s in spec.split(",") if s.strip()]
    return alias.strip(), specs if len(specs) > 1 else specs[0]


def _cmd_serve(args: argparse.Namespace) -> int:
    from ractogateway.server import GatewayServerConfig, serve

    cfg = GatewayServerConfig.from_file(args.config) if args.config else GatewayServerConfig()
    updates: dict[str, Any] = {}
    if args.model:
        updates["models"] = {**cfg.models, **dict(_parse_alias(m) for m in args.model)}
    if args.only_aliases:
        updates["allow_any_model"] = False
    elif args.allow_any_model:
        updates["allow_any_model"] = True
    if args.api_key:
        updates["api_keys"] = [*cfg.api_keys, *args.api_key]
    if args.retries is not None:
        updates["retry_attempts"] = args.retries
    if args.pii:
        updates["pii_redaction"] = True
    if args.block_injection:
        updates["block_prompt_injection"] = True
    if args.prompt_caching:
        updates["prompt_caching"] = True
    if args.budget_usd_per_day is not None:
        updates["budget_usd_per_day"] = args.budget_usd_per_day
    if updates:
        cfg = GatewayServerConfig.model_validate({**cfg.model_dump(), **updates})
    if args.host not in ("127.0.0.1", "localhost", "::1") and not cfg.api_keys:
        if not args.allow_unauthenticated:
            print(
                "error: refusing to serve on a non-local address without --api-key; anyone "
                "who can reach this port could spend your provider credits. Pass "
                "--allow-unauthenticated if a proxy in front enforces auth.",
                file=sys.stderr,
            )
            return 2
        print("warning: serving without authentication.", file=sys.stderr)
    serve(
        cfg,
        host=args.host,
        port=args.port,
        allow_unauthenticated=bool(args.allow_unauthenticated),
    )
    return 0


def _cmd_providers() -> int:
    from ractogateway.factory import PROVIDER_PRESETS

    native = [
        ("openai", "OPENAI_API_KEY"),
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("google / gemini", "GEMINI_API_KEY"),
        ("bedrock", "AWS credentials"),
        ("ollama", "(local, none)"),
        ("huggingface / hf", "HF_TOKEN"),
        ("azure", "AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT"),
    ]
    rows = native + [(name, p.api_key_env) for name, p in sorted(PROVIDER_PRESETS.items())]
    width = max(len(r[0]) for r in rows)
    for name, env in rows:
        print(f"{name.ljust(width)}  {env}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``ractogateway`` console script."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "chat":
            return _cmd_chat(args)
        if args.command == "serve":
            return _cmd_serve(args)
        if args.command == "providers":
            return _cmd_providers()
        if args.command == "version":
            from ractogateway._version import __version__

            print(__version__)
            return 0
    except KeyboardInterrupt:
        return 130
    except (ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # boundary: cleaned up / converted, then re-raised
        from ractogateway.exceptions import RactoGatewayError

        if isinstance(exc, RactoGatewayError):
            print(f"error: {exc}", file=sys.stderr)
            return 1
        raise
    return 2  # pragma: no cover - argparse enforces a command


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
