"""Error type surfaced to the MCP client as a tool error (isError=true)."""

from mcp.server.mcpserver.exceptions import ToolError

# How long a failed search for OpenFOAM, ParaView or the GPU engine is remembered before trying again.
RETRY_AFTER_S = 60.0


class FoamError(ToolError):
    """A user-facing failure: bad arguments, missing files, failed OpenFOAM commands."""
