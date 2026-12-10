// Trusted proxy on the sandbox origin; the MCP server's HTML has an opaque origin.
if (window === window.top || !document.referrer) {
  throw new Error("Open this sandbox through the demo host.");
}
const host = new URL(document.referrer).origin;
const inner = document.createElement("iframe");
inner.setAttribute("sandbox", "allow-scripts");
document.body.append(inner);

const prefix = "ui/notifications/sandbox-";
window.addEventListener("message", (event) => {
  const { data, origin, source } = event;
  if (!data || typeof data !== "object") return;
  if (source === window.parent && origin === host) {
    if (data.method === `${prefix}resource-ready` && typeof data.params?.html === "string") {
      inner.srcdoc = data.params.html;
    } else if (!data.method?.startsWith?.(prefix)) {
      inner.contentWindow?.postMessage(data, "*"); // Opaque origin: match the window on receipt.
    }
  } else if (source === inner.contentWindow && origin === "null" && !data.method?.startsWith?.(prefix)) {
    window.parent.postMessage(data, host);
  }
});

window.parent.postMessage({ jsonrpc: "2.0", method: `${prefix}proxy-ready`, params: {} }, host);
