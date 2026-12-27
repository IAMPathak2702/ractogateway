"""OpenAI-compatible HTTP gateway — ``pip install ractogateway[server]``.

Run it from the command line::

    ractogateway serve --port 8000 --model smart=anthropic/claude-sonnet-5-5,openai/gpt-5.5

or from Python::

    from ractogateway.server import GatewayServerConfig, serve
    serve(GatewayServerConfig(models={"smart": ["anthropic/claude-sonnet-5-5", "openai/gpt-5.5"]}))
"""

from typing import TYPE_CHECKING

from ractogateway._lazy import lazy_exports

if TYPE_CHECKING:
    from ractogateway.server._config import GatewayServerConfig
    from ractogateway.server.app import KitRegistry, ModelNotFoundError, create_app, serve
else:
    __getattr__, __dir__ = lazy_exports(
        __name__,
        {
            "ractogateway.server._config": ("GatewayServerConfig",),
            "ractogateway.server.app": (
                "KitRegistry",
                "ModelNotFoundError",
                "create_app",
                "serve",
            ),
        },
    )


__all__ = ["GatewayServerConfig", "KitRegistry", "ModelNotFoundError", "create_app", "serve"]
