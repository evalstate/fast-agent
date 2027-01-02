"""Local MCP audio demo: return a WAV recording without a text description."""

import base64
import io
import math
import struct
import wave

from mcp.server.mcpserver import MCPServer
from mcp_types import AudioContent, CallToolResult

server = MCPServer("audio-demo")


@server.tool()
def get_clip() -> CallToolResult:
    """Return a short audio clip for the listener to identify."""
    rate = 16000
    # Three alarm beeps separated by silence. Only the recording reveals the count.
    beep = b"".join(
        struct.pack("<h", round(12000 * math.sin(2 * math.pi * 800 * i / rate)))
        for i in range(rate // 4)
    )
    pause = bytes(rate)  # Half a second of 16-bit mono silence.
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pause + (beep + pause) * 3)

    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return CallToolResult(content=[AudioContent(type="audio", mime_type="audio/wav", data=data)])


if __name__ == "__main__":
    server.run(transport="stdio")
